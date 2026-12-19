"""Append-only audit log: every request, decision, approval and result on this device.

There is no method to switch it off, change or delete entries, and the database itself refuses UPDATE and DELETE.
Each entry includes the hash of the one before it, so `verify()` finds entries that were altered or removed from
the middle by someone who edited the file directly. If an entry cannot be written, the gate does not let the
action run.

Limit: a person with full control of this machine can replace the whole file, or cut entries off the end.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional

_FIELDS = ("ts", "event", "task_id", "action_hash", "tool", "operation", "risk", "origin", "requester", "approver",
           "outcome", "detail")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, event TEXT NOT NULL, task_id TEXT, action_hash TEXT, tool TEXT, operation TEXT, risk TEXT,
    origin TEXT, requester TEXT, approver TEXT, outcome TEXT, detail TEXT,
    prev_hash TEXT NOT NULL, hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_task ON audit(task_id);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
"""
GENESIS = "0" * 64
MAX_DETAIL = 2000


def _digest(prev: str, values: Dict[str, Any]) -> str:
    body = json.dumps([values.get(f) for f in _FIELDS], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256((prev + body).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.executescript(_SCHEMA)
        os.chmod(self.path, 0o600)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def record(self, event: str, *, detail: Any = "", **values: Any) -> None:
        from intelligence.memory.scrub import scrub_secrets

        text = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False, default=str)
        row = {f: values.get(f) for f in _FIELDS}
        row.update(ts=time.time(), event=event, detail=scrub_secrets(text)[:MAX_DETAIL])
        with closing(self._conn()) as c:
            c.execute("BEGIN IMMEDIATE")  # two processes must not extend the same entry
            last = c.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else GENESIS
            c.execute(f"INSERT INTO audit ({', '.join(_FIELDS)}, prev_hash, hash) "
                      f"VALUES ({', '.join('?' * (len(_FIELDS) + 2))})",
                      (*(row[f] for f in _FIELDS), prev, _digest(prev, row)))
            c.execute("COMMIT")

    def entries(self, limit: int = 100, task_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Latest entries, newest first."""
        where, args = ("WHERE task_id = ?", [task_id]) if task_id else ("", [])
        with closing(self._conn()) as c:
            rows = c.execute(f"SELECT * FROM audit {where} ORDER BY seq DESC LIMIT ?", (*args, limit)).fetchall()
        return [dict(r) for r in rows]

    def verify(self) -> Optional[int]:
        """None if the chain is intact, else the number of the first entry that does not fit."""
        prev, expected = GENESIS, 1
        with closing(self._conn()) as c:
            for row in c.execute("SELECT * FROM audit ORDER BY seq"):
                if row["seq"] != expected or row["prev_hash"] != prev or _digest(prev, dict(row)) != row["hash"]:
                    return expected
                prev, expected = row["hash"], expected + 1
        return None
