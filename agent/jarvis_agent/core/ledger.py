"""What this device did with each task it was given, kept on disk.

The requester re-sends unfinished tasks after every reconnect, so a device that restarted must know whether a
task is new, finished, or was cut off half-way. A task whose side effects may have started is never run again:
the requester is told it was interrupted and decides.

    accepted   -> nothing happened yet (e.g. waiting for approval): safe to run
    executing  -> side effects may have started
    completed  -> the stored completion is re-sent
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Optional

KEEP_DAYS = 7
KEEP_ROWS = 2000


class TaskLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.execute("CREATE TABLE IF NOT EXISTS tasks (task_id TEXT PRIMARY KEY, state TEXT NOT NULL, "
                      "completion TEXT, updated_at REAL NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS complete_since (at REAL NOT NULL)")
            if c.execute("SELECT 1 FROM complete_since").fetchone() is None:
                c.execute("INSERT INTO complete_since VALUES (?)", (time.time(),))
            old = time.time() - KEEP_DAYS * 86400
            extra = c.execute("SELECT updated_at FROM tasks ORDER BY updated_at DESC LIMIT 1 OFFSET ?",
                              (KEEP_ROWS,)).fetchone()
            before = max(old, extra[0] if extra else 0)
            c.execute("DELETE FROM tasks WHERE updated_at <= ?", (before,))
            c.execute("UPDATE complete_since SET at = max(at, ?)", (before,))
        os.chmod(self.path, 0o600)  # completions hold command output

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def mark(self, task_id: str, state: str, completion: Optional[Dict[str, Any]] = None) -> None:
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO tasks VALUES (?,?,?,?) ON CONFLICT(task_id) DO UPDATE SET state = excluded.state, "
                      "completion = excluded.completion, updated_at = excluded.updated_at",
                      (task_id, state, json.dumps(completion) if completion else None, time.time()))

    def known_for(self) -> float:
        """For how many seconds every task given to this device has been noted here. A younger task that is missing
        was never received."""
        with closing(self._conn()) as c:
            return time.time() - c.execute("SELECT at FROM complete_since").fetchone()[0]

    def get(self, task_id: str) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
        with closing(self._conn()) as c:
            row = c.execute("SELECT state, completion FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        return (row[0], json.loads(row[1]) if row[1] else None) if row else (None, None)
