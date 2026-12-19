"""SQLite conversation log implementing `ConversationStore` (user + final assistant turns)."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional

from intelligence.memory.scrub import scrub_secrets

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversation_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_session ON conversation_messages(session_id, id);
"""


class ConversationLog:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executescript(_SCHEMA)

    def add_message(self, session_id: str, role: str, content: str, tool_calls: Optional[list] = None) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO conversation_messages (session_id, role, content, tool_calls, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, role, scrub_secrets(content), json.dumps(tool_calls) if tool_calls else None, time.time()),
            )

    def recent_messages(self, session_id: str, limit: int) -> List[Dict[str, Any]]:
        """The *latest* `limit` messages, returned oldest-first."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT role, content, tool_calls FROM conversation_messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, max(0, limit)),
            ).fetchall()
        return [{"role": r, "content": c, **({"untrusted": True} if t and "untrusted" in t else {})}
                for r, c, t in reversed(rows)]

    def delete_session(self, session_id: str) -> int:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            return conn.execute("DELETE FROM conversation_messages WHERE session_id = ?", (session_id,)).rowcount
