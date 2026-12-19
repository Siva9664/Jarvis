"""Tasks handed over for a device that may be offline. Kept on disk, so they survive a restart of this device.

    waiting   not delivered yet
    sent      delivered at least once; no result so far
    done      finished, failed, cancelled or expired (see `result`)
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from shared.protocols import TaskRequest

KEEP_DAYS = 7


class TaskQueue:
    def __init__(self, path: Optional[Path] = None):
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        if path:
            os.chmod(path, 0o600)  # results hold command output
        self._run("CREATE TABLE IF NOT EXISTS queue (task_id TEXT PRIMARY KEY, target TEXT NOT NULL, "
                  "request TEXT NOT NULL, state TEXT NOT NULL, result TEXT, created_at REAL NOT NULL, "
                  "expires_at REAL NOT NULL)")
        self._run("DELETE FROM queue WHERE state = 'done' AND created_at < ?", time.time() - KEEP_DAYS * 86400)

    def _run(self, sql: str, *args: Any) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def add(self, request: TaskRequest) -> None:
        self._run("INSERT INTO queue VALUES (?,?,?,'waiting',NULL,?,?)", request.task_id, request.target_device,
                  request.model_dump_json(), request.created_at, request.expires_at)

    def mark_sent(self, task_id: str) -> None:
        self._run("UPDATE queue SET state = 'sent' WHERE task_id = ? AND state = 'waiting'", task_id)

    def finish(self, task_id: str, result: Dict[str, Any]) -> None:
        self._run("UPDATE queue SET state = 'done', result = ? WHERE task_id = ? AND state != 'done'",
                  json.dumps(result), task_id)

    def unfinished(self) -> List["tuple[TaskRequest, bool]"]:
        """(request, whether it was already sent)"""
        return [(TaskRequest.model_validate_json(r["request"]), r["state"] == "sent")
                for r in self._run("SELECT * FROM queue WHERE state != 'done' ORDER BY created_at")]

    def entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        out = []
        for r in self._run("SELECT * FROM queue ORDER BY created_at DESC LIMIT ?", limit):
            request = json.loads(r["request"])
            out.append({"task_id": r["task_id"], "device": r["target"], "state": r["state"],
                        "task_type": request["task_type"], "project": request["project"], "steps": request["steps"],
                        "created_at": r["created_at"], "expires_at": r["expires_at"],
                        "result": json.loads(r["result"]) if r["result"] else None})
        return out

    def close(self) -> None:
        with self._lock:
            self._db.close()
