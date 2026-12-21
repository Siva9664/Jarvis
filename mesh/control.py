"""The owner's decisions for other devices: approval answers, cancellations and emergency stops.

A lost "stop" is worse than a lost question, so these are kept on disk until the device confirms that it acted on them.
They are sent again after every reconnect; the receiving device remembers what it already did, so repeating is harmless.

    waiting     not sent yet, the device is offline
    sent        sent, not confirmed
    confirmed   the device did it
    refused     the device answered that it did not do it (see `detail`)
    expired     never confirmed, and too late to send
    withdrawn   no longer wanted, for example an approval after an emergency stop

Until a device confirms, the owner sees "unconfirmed". A PIN is never written to disk: after a restart of this device, an
answer that carried one is withdrawn and the question has to be answered again.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mesh import protocol as P

KEEP_SECONDS = 8 * 86400  # longer than any task lives
CONTROL_SECONDS = 7 * 86400
MAX_ID = 64
_ORDER = {P.ESTOP: 0, P.TASK_CANCEL: 1, P.APPROVAL_RESOLVED: 2}
_OPEN = "('waiting', 'sent')"


class ControlLog:
    def __init__(self, path: Optional[Path] = None):
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._pins: Dict[str, str] = {}
        if path:
            os.chmod(path, 0o600)
        self._run("CREATE TABLE IF NOT EXISTS control (id TEXT PRIMARY KEY, peer TEXT NOT NULL, type TEXT NOT NULL, "
                  "about TEXT NOT NULL, body TEXT NOT NULL, has_pin INTEGER NOT NULL, state TEXT NOT NULL, "
                  "detail TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL)")
        self._run("CREATE TABLE IF NOT EXISTS handled (peer TEXT NOT NULL, id TEXT NOT NULL, type TEXT NOT NULL, "
                  "about TEXT NOT NULL, answer TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY (peer, id))")
        self._run(f"UPDATE control SET state = 'withdrawn', detail = 'this device restarted and does not keep PINs; "
                  f"answer again' WHERE has_pin = 1 AND state IN {_OPEN}")
        self.tidy()

    def _run(self, sql: str, *args: Any) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def tidy(self) -> None:
        now = time.time()
        self._run(f"UPDATE control SET state = 'expired' WHERE expires_at <= ? AND state IN {_OPEN}", now)
        self._run("DELETE FROM control WHERE created_at < ?", now - KEEP_SECONDS)
        self._run("DELETE FROM handled WHERE at < ?", now - KEEP_SECONDS)
        still = {r["id"] for r in self._run(f"SELECT id FROM control WHERE has_pin = 1 AND state IN {_OPEN}")}
        self._pins = {k: v for k, v in self._pins.items() if k in still}

    # --- what this device decided ---
    def add(self, peer: str, msg_type: str, body: Dict[str, Any], about: str, expires_at: float) -> str:
        """A new decision about the same thing replaces the earlier one."""
        self.withdraw("replaced by a later decision", peer=peer, msg_type=msg_type, about=about)
        control_id, pin = uuid.uuid4().hex, body.get("pin")
        if pin is not None:
            body = {**body, "pin": None}
            self._pins[control_id] = pin
        self._run("INSERT INTO control VALUES (?,?,?,?,?,?,'waiting','',?,?)", control_id, peer, msg_type, about,
                  json.dumps(body), int(pin is not None), time.time(), expires_at)
        return control_id

    def due(self, peer: str) -> List[Tuple[str, str, Dict[str, Any]]]:
        """(id, type, body) of what this device has not confirmed. Stops come first, approvals last."""
        self.tidy()
        rows = self._run(f"SELECT * FROM control WHERE peer = ? AND state IN {_OPEN} ORDER BY created_at", peer)
        out = []
        for r in sorted(rows, key=lambda r: _ORDER.get(r["type"], 9)):
            body = json.loads(r["body"])
            if r["has_pin"]:
                body["pin"] = self._pins.get(r["id"])
            out.append((r["id"], r["type"], body))
        return out

    def mark_sent(self, control_id: str) -> None:
        self._run("UPDATE control SET state = 'sent' WHERE id = ? AND state = 'waiting'", control_id)

    def settle(self, peer: str, control_id: str, ok: bool, detail: str) -> Optional[Tuple[str, str]]:
        """The device answered. Returns (type, about) the first time, so the caller can act on it."""
        rows = self._run("UPDATE control SET state = ?, detail = ? WHERE id = ? AND peer = ? AND "
                         "state IN ('waiting', 'sent', 'expired') RETURNING type, about",
                         "confirmed" if ok else "refused", detail[:300], control_id, peer)
        self._pins.pop(control_id, None)
        return (rows[0]["type"], rows[0]["about"]) if rows else None

    def withdraw(self, why: str, *, peer: Optional[str] = None, msg_type: Optional[str] = None,
                 about: Optional[str] = None) -> None:
        where, args = f"state IN {_OPEN}", [why]
        for column, value in (("peer", peer), ("type", msg_type), ("about", about)):
            if value is not None:
                where += f" AND {column} = ?"
                args.append(value)
        self._run(f"UPDATE control SET state = 'withdrawn', detail = ? WHERE {where}", *args)

    def cancelled(self, peer: str, task_id: str) -> bool:
        """Whether the owner cancelled this task, so it must not be sent any more."""
        return bool(self._run("SELECT 1 FROM control WHERE peer = ? AND type = ? AND about = ? AND state != 'refused'",
                              peer, P.TASK_CANCEL, task_id))

    def answered(self, peer: str, approval_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM control WHERE peer = ? AND type = ? AND about = ? AND "
                              "state IN ('waiting', 'sent', 'confirmed')", peer, P.APPROVAL_RESOLVED, approval_id))

    def entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Newest first, as shown to the owner."""
        self.tidy()
        why = {"waiting": "The device is offline. It will be told when it reconnects.",
               "sent": "Sent, but the device has not confirmed it.",
               "expired": "The device never confirmed it, and it is too late to send it again."}
        out = []
        for r in self._run("SELECT * FROM control ORDER BY created_at DESC LIMIT ?", limit):
            body, state = json.loads(r["body"]), r["state"]
            what = {P.TASK_CANCEL: "cancel", P.ESTOP: "emergency stop" if body.get("active") else "lift emergency stop",
                    P.APPROVAL_RESOLVED: "approve" if body.get("approved") else "refuse"}[r["type"]]
            out.append({"id": r["id"], "device": r["peer"], "what": what, "about": r["about"], "state": state,
                        "status": "unconfirmed" if state in why else state, "detail": r["detail"] or why.get(state, ""),
                        "created_at": r["created_at"], "expires_at": r["expires_at"]})
        return out

    # --- what other devices decided ---
    def handled(self, peer: str, control_id: str) -> Optional[Dict[str, Any]]:
        rows = self._run("SELECT answer FROM handled WHERE peer = ? AND id = ?", peer, control_id)
        return json.loads(rows[0]["answer"]) if rows else None

    def remember(self, peer: str, control_id: str, msg_type: str, about: str, answer: Dict[str, Any]) -> None:
        self._run("INSERT OR REPLACE INTO handled VALUES (?,?,?,?,?,?)", peer, control_id, msg_type, about,
                  json.dumps(answer), time.time())

    def was_cancelled_by(self, peer: str, task_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM handled WHERE peer = ? AND type = ? AND about = ?", peer, P.TASK_CANCEL,
                              task_id))

    def close(self) -> None:
        with self._lock:
            self._db.close()
