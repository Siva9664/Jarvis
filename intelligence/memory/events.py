"""Append-only log of memory changes, and the rules that make every device end up with the same memory.

Each change is one event. It names the events it was based on (`prev`), so a later edit is told apart from two edits
made without knowing of each other, whatever the clocks say. A hybrid logical clock (wall time, counter, device) only
decides which of two such edits is shown first; the other is kept and reported as a conflict.

    shown         the newest event no other event is based on
    conflict      several of those, with different text
    forgotten     every event that is not based on the "forget" is dead, and its text is erased

The result depends only on the set of events, never on the order they arrive in.

Events of `local_only` memories are logged without their text and without a sequence number: there is nothing to export.
A device copies what it is missing by comparing how far it has got with each log (`have`). A log belongs to one store,
not to one device, so a device that lost its data never reuses numbers.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

LOCAL_ONLY, TRUSTED_DEVICES = "local_only", "trusted_devices"
SHARE_SCOPES = (LOCAL_ONLY, TRUSTED_DEVICES)
PAGE_EVENTS, PAGE_BYTES = 500, 1_000_000
MAX_AHEAD_MS = 24 * 3600 * 1000  # a device whose clock is wrong must not drag ours along
MAX_TEXT = 20_000
_NAME = re.compile(r"[\w:./ -]{1,200}")
_HLC = re.compile(r"\d{13}-\d{6}-[\w:./-]{1,200}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_events (
    id TEXT PRIMARY KEY,
    log TEXT NOT NULL,
    seq INTEGER,                      -- NULL: local_only, never exported
    hlc TEXT NOT NULL,
    op TEXT NOT NULL,                 -- set | forget
    memory_id TEXT NOT NULL,
    prev TEXT NOT NULL,
    data TEXT,                        -- NULL: forgotten, replaced before it got here, refused or local_only
    device TEXT,
    refused INTEGER NOT NULL DEFAULT 0,
    received_at REAL NOT NULL,
    UNIQUE (log, seq)
);
CREATE INDEX IF NOT EXISTS idx_events_memory ON memory_events(memory_id);
CREATE TABLE IF NOT EXISTS memory_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class State:
    """What the events of one memory add up to."""

    def __init__(self, rows: Sequence[sqlite3.Row]):
        events = {r["id"]: r for r in rows}
        before: Dict[str, Set[str]] = {}

        def ancestors(event_id: str) -> Set[str]:
            if event_id not in before:
                found: Set[str] = set()
                todo = list(json.loads(events[event_id]["prev"]))
                while todo:
                    e = todo.pop()
                    if e not in found:
                        found.add(e)
                        todo += json.loads(events[e]["prev"]) if e in events else []
                before[event_id] = found
            return before[event_id]

        valid = [e for e, r in events.items() if not r["refused"]]
        forgets = [e for e in valid if events[e]["op"] == "forget"]
        self.dead = [e for e in events if e not in forgets and any(f not in ancestors(e) for f in forgets)]
        replaced = set().union(*(ancestors(e) for e in valid)) if valid else set()
        heads = [events[e] for e in valid if e not in replaced]
        self.heads = sorted(heads, key=lambda r: (r["hlc"], r["id"]), reverse=True)
        self.live = [r for r in self.heads if r["op"] == "set" and r["id"] not in self.dead]
        self.shown = next((r for r in self.live if r["data"]), None)
        texts = {json.loads(r["data"])["content"].strip() for r in self.live if r["data"]}
        self.conflict = len(texts) > 1


class EventLog:
    """Works on the store's own connection, so a memory and its event are written together or not at all."""

    def __init__(self, conn: sqlite3.Connection, device: Optional[str]):
        self.device = device or "this-device"
        conn.executescript(SCHEMA)
        conn.execute("INSERT OR IGNORE INTO memory_meta VALUES ('log', ?)", (f"{self.device}/{uuid.uuid4().hex[:8]}",))
        self.log = self._meta(conn, "log")

    @staticmethod
    def _meta(conn: sqlite3.Connection, name: str) -> Optional[str]:
        row = conn.execute("SELECT value FROM memory_meta WHERE name = ?", (name,)).fetchone()
        return row[0] if row else None

    # --- clock -----------------------------------------------------------------
    def _tick(self, conn: sqlite3.Connection, seen: Optional[str] = None) -> str:
        now = int(time.time() * 1000)
        last = self._meta(conn, "clock") or "0-0"
        known = [tuple(int(p) for p in last.split("-")[:2])]
        if seen:
            remote = tuple(int(p) for p in seen.split("-")[:2])
            if remote[0] <= now + MAX_AHEAD_MS:
                known.append(remote)
        ms, count = max(known)
        ms, count = (now, 0) if now > ms else (ms, count + 1)
        conn.execute("INSERT INTO memory_meta VALUES ('clock', ?) ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                     (f"{ms}-{count}",))
        return f"{ms:013d}-{count:06d}-{self.device}"

    # --- writing ---------------------------------------------------------------
    def state(self, conn: sqlite3.Connection, memory_id: str) -> State:
        return State(conn.execute("SELECT * FROM memory_events WHERE memory_id = ?", (memory_id,)).fetchall())

    def record(self, conn: sqlite3.Connection, memory_id: str, op: str, scope: str,
               data: Optional[Dict[str, Any]] = None, prev: Optional[List[str]] = None) -> None:
        """Log a change made on this device. It replaces everything known here about this memory."""
        shared = scope == TRUSTED_DEVICES
        if prev is None:
            heads = self.state(conn, memory_id).heads
            prev = [r["id"] for r in heads if not shared or r["seq"] is not None]
        seq = None
        if shared:
            seq = conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM memory_events WHERE log = ?",
                               (self.log,)).fetchone()[0]
        event_id = f"{self.log}:{seq}" if shared else f"{self.log}:local:{uuid.uuid4().hex}"
        conn.execute("INSERT INTO memory_events VALUES (?,?,?,?,?,?,?,?,?,0,?)", (
            event_id, self.log, seq, self._tick(conn), op, memory_id, json.dumps(prev),
            json.dumps(data, ensure_ascii=False) if shared and data else None, self.device, time.time()))
        if op == "forget":
            self.erase(conn, memory_id)

    def erase(self, conn: sqlite3.Connection, memory_id: str) -> None:
        conn.executemany("UPDATE memory_events SET data = NULL WHERE id = ?",
                         [(e,) for e in self.state(conn, memory_id).dead])

    # --- exchanging ------------------------------------------------------------
    @staticmethod
    def have(conn: sqlite3.Connection) -> Dict[str, List[int]]:
        """{log: [number up to which nothing is missing, and single numbers after that]}"""
        out: Dict[str, List[int]] = {}
        for log, seq in conn.execute("SELECT log, seq FROM memory_events WHERE seq IS NOT NULL ORDER BY log, seq"):
            known = out.setdefault(log, [0])
            if len(known) == 1 and seq == known[0] + 1:
                known[0] = seq
            else:
                known.append(seq)
        return out

    def missing(self, conn: sqlite3.Connection, have: Any) -> "tuple[List[Dict[str, Any]], bool]":
        """(events a device with `have` lacks, whether there are more). Text only where it still counts."""
        have = have if isinstance(have, dict) else {}
        out: List[Dict[str, Any]] = []
        size = 0
        states: Dict[str, State] = {}
        for r in conn.execute("SELECT * FROM memory_events WHERE seq IS NOT NULL AND refused = 0 ORDER BY hlc, id"):
            known = have.get(r["log"])
            if (isinstance(known, list) and known and isinstance(known[0], int)
                    and (r["seq"] <= known[0] or r["seq"] in known)):
                continue
            state = states.get(r["memory_id"]) or states.setdefault(r["memory_id"], self.state(conn, r["memory_id"]))
            data = json.loads(r["data"]) if r["data"] and any(h["id"] == r["id"] for h in state.live) else None
            event = {"log": r["log"], "seq": r["seq"], "hlc": r["hlc"], "op": r["op"], "memory_id": r["memory_id"],
                     "prev": json.loads(r["prev"]), "device": r["device"], "data": data}
            size += len(json.dumps(event))
            if out and (len(out) >= PAGE_EVENTS or size > PAGE_BYTES):
                return out, True
            out.append(event)
        return out, False

    def receive(self, conn: sqlite3.Connection, event: Any,
                refuse: Callable[[Dict[str, Any]], bool]) -> "tuple[Optional[str], str]":
        """(memory it is about, "new" | "known" | "refused" | "invalid")"""
        if not valid(event):
            return None, "invalid"
        event_id = f"{event['log']}:{event['seq']}"
        if event["log"] == self.log:
            return None, "known"  # only this store adds to its own log
        if conn.execute("SELECT 1 FROM memory_events WHERE id = ?", (event_id,)).fetchone():
            return None, "known"
        data, refused = event.get("data"), False
        if event["op"] == "set" and data is not None and refuse(data):
            data, refused = None, True  # remembered as seen, so it is not sent again and again
        conn.execute("INSERT INTO memory_events VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            event_id, event["log"], event["seq"], event["hlc"], event["op"], event["memory_id"],
            json.dumps(event["prev"]), json.dumps(data, ensure_ascii=False) if data else None, event.get("device"),
            int(refused), time.time()))
        self._tick(conn, event["hlc"])
        if not refused:
            self.erase(conn, event["memory_id"])
        return event["memory_id"], "refused" if refused else "new"


def valid(event: Any) -> bool:
    """A paired device is trusted, its data is checked all the same."""
    if not isinstance(event, dict):
        return False
    texts = [event.get(k) for k in ("log", "memory_id", "device")]
    prev, data, seq = event.get("prev"), event.get("data"), event.get("seq")
    return (all(isinstance(t, str) and _NAME.fullmatch(t) for t in texts)
            and isinstance(seq, int) and not isinstance(seq, bool) and 0 < seq < 2**53
            and isinstance(event.get("hlc"), str) and _HLC.fullmatch(event["hlc"]) is not None
            and event.get("op") in ("set", "forget")
            and isinstance(prev, list) and len(prev) <= 100 and all(isinstance(p, str) and len(p) < 300 for p in prev)
            and (data is None or (event["op"] == "set" and isinstance(data, dict)
                                  and isinstance(data.get("content"), str)
                                  and 0 < len(data["content"].strip()) <= MAX_TEXT)))
