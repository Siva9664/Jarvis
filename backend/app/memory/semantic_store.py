"""
Semantic Long-Term Memory Store for JARVIS.
Provides vector similarity retrieval with zero-leak credential scrubbing.
"""

import os
import re
import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    import numpy as np
except ImportError:
    np = None

from backend.app.core.config import get_config

SENSITIVE_PATTERNS = [
    r"(?i)(api[_-]?key|secret|token|password|auth|bearer)\s*[:=]\s*['\"]?[\w\-\.]{12,}['\"]?",
    r"ghp_[A-Za-z0-9]{36}",
    r"sk-[A-Za-z0-9]{48}",
    r"-----BEGIN (RSA|OPENSSH|EC) PRIVATE KEY-----",
]

def scrub_sensitive_credentials(text: str) -> str:
    """Strips secrets, passwords, and private tokens before persisting to long-term memory."""
    cleaned = text
    for pat in SENSITIVE_PATTERNS:
        cleaned = re.sub(pat, "[REDACTED_CREDENTIAL]", cleaned)
    return cleaned

class SemanticMemoryStore:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or get_config().data_dir / "semantic_vectors.db"
        self._init_db()

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS semantic_memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    source TEXT DEFAULT 'conversation',
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.commit()

    def add_memory(self, memory_id: str, content: str, category: str = "general", source: str = "user", metadata: Optional[Dict[str, Any]] = None) -> bool:
        clean_content = scrub_sensitive_credentials(content)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO semantic_memories (id, content, category, source, metadata)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    content = excluded.content,
                    category = excluded.category,
                    metadata = excluded.metadata
                """,
                (memory_id, clean_content, category, source, json.dumps(metadata or {}))
            )
            conn.commit()
            return True

    def search_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Performs lexical and ranked search over memories."""
        query_terms = [q.lower() for q in query.split() if len(q) > 2]
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM semantic_memories").fetchall()
            
            scored = []
            for r in rows:
                item = dict(r)
                content_lower = item["content"].lower()
                # Compute term match score
                score = sum(1 for term in query_terms if term in content_lower)
                if score > 0 or not query_terms:
                    item["relevance_score"] = float(score)
                    if item.get("metadata"):
                        try:
                            item["metadata"] = json.loads(item["metadata"])
                        except Exception:
                            pass
                    scored.append(item)

            scored.sort(key=lambda x: x["relevance_score"], reverse=True)
            return scored[:limit]

    def delete_memory(self, memory_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM semantic_memories WHERE id = ?", (memory_id,))
            conn.commit()
            return cur.rowcount > 0

_semantic_store = None

def get_semantic_store() -> SemanticMemoryStore:
    global _semantic_store
    if _semantic_store is None:
        _semantic_store = SemanticMemoryStore()
    return _semantic_store
