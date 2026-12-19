"""
SQLite-backed long-term memory for Jarvis.
Stores conversational sessions, structured user preferences/facts, and task history.
"""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from agent.jarvis_agent.core.settings import get_settings
from intelligence.memory.scrub import scrub_secrets


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SQLiteMemory:
    def __init__(self, db_path: Optional[Path] = None):
        settings = get_settings()
        self.db_path = db_path or settings.db_path
        self._init_db()

    @contextmanager
    def _get_connection(self) -> Iterator[sqlite3.Connection]:
        """Commit on success, roll back on error, and always close the connection."""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        with closing(conn), conn:
            yield conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Conversations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Key-value facts and long-term user preferences
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Autonomous tasks log
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    project_path TEXT,
                    log TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    finished_at TIMESTAMP
                );
            """)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ):
        tool_calls_str = json.dumps(tool_calls) if tool_calls else None
        content = scrub_secrets(content or "")
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, tool_calls_str),
            )

    def get_messages(self, session_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        """The latest `limit` messages of the session, oldest first."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT role, content, tool_calls, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            )
            rows = list(reversed(cursor.fetchall()))
            results = []
            for row in rows:
                item = {
                    "role": row["role"],
                    "content": row["content"],
                }
                if row["tool_calls"]:
                    try:
                        item["tool_calls"] = json.loads(row["tool_calls"])
                    except Exception:
                        pass
                results.append(item)
            return results

    def set_fact(self, key: str, value: str, category: str = "general"):
        value = scrub_secrets(value)
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO facts (key, value, category, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value, category),
            )

    def get_fact(self, key: str) -> Optional[str]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT value FROM facts WHERE key = ?", (key,))
            row = cursor.fetchone()
            return row["value"] if row else None

    def get_all_facts(self) -> Dict[str, str]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT key, value FROM facts ORDER BY category, key")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    def search_facts(self, keyword: str) -> List[Dict[str, str]]:
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT key, value, category FROM facts
                WHERE key LIKE ? ESCAPE '\\' OR value LIKE ? ESCAPE '\\'
                """,
                (f"%{_escape_like(keyword)}%", f"%{_escape_like(keyword)}%"),
            )
            return [dict(row) for row in cursor.fetchall()]

    def recent_messages(self, session_id: str, limit: int) -> List[Dict[str, Any]]:
        """`intelligence.core.ConversationStore`: user/assistant turns only, latest `limit`, oldest first."""
        msgs = [m for m in self.get_messages(session_id, limit=limit * 3) if m["role"] in ("user", "assistant")]
        return [{"role": m["role"], "content": m["content"],
                 **({"untrusted": True} if "untrusted" in str(m.get("tool_calls")) else {})}
                for m in msgs if m["content"]][-limit:]

    def log_task(self, title: str, status: str, project_path: str = "", log: str = "") -> int:
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tasks (title, status, project_path, log)
                VALUES (?, ?, ?, ?)
                """,
                (title, status, project_path, log),
            )
            return cursor.lastrowid
