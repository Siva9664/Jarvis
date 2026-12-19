"""Model registry: which model each device runs, with gated promotion and rollback.

Every model the lab produces (or every base model we benchmark) is registered
with its measured metrics. `promote()` makes a model active only if it is at
least as good as the current active one on the same benchmark (unless
forced), and records the previous active model so `rollback()` can restore
it in one step. The intelligence runtime reads `active()` to pick its model.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    name TEXT PRIMARY KEY,
    role TEXT NOT NULL DEFAULT 'chat',
    backend TEXT NOT NULL,          -- ollama | llamacpp | transformers
    ref TEXT NOT NULL,              -- ollama tag, GGUF path, or HF directory
    base TEXT,
    metrics TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'candidate',   -- candidate | active | retired | rejected
    created_at REAL NOT NULL,
    promoted_at REAL
);
CREATE TABLE IF NOT EXISTS promotions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    from_name TEXT,
    to_name TEXT NOT NULL,
    reason TEXT,
    at REAL NOT NULL
);
"""

GATE_METRIC = "pass_rate"


class RegistryError(RuntimeError):
    pass


@dataclass
class ModelEntry:
    name: str
    backend: str
    ref: str
    role: str = "chat"
    base: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    status: str = "candidate"
    created_at: float = 0.0
    promoted_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            import os

            db_path = Path(os.getenv("JARVIS_MODEL_REGISTRY",
                                     Path.home() / ".local" / "share" / "jarvis" / "models.db"))
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row(r: sqlite3.Row) -> ModelEntry:
        return ModelEntry(name=r["name"], backend=r["backend"], ref=r["ref"], role=r["role"], base=r["base"],
                          metrics=json.loads(r["metrics"]), status=r["status"], created_at=r["created_at"],
                          promoted_at=r["promoted_at"])

    def register(self, name: str, backend: str, ref: str, metrics: Optional[Dict[str, Any]] = None,
                 base: Optional[str] = None, role: str = "chat") -> ModelEntry:
        with closing(self._conn()) as c, c:
            c.execute(
                "INSERT INTO models (name, role, backend, ref, base, metrics, created_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET metrics = excluded.metrics, ref = excluded.ref",
                (name, role, backend, ref, base, json.dumps(metrics or {}), time.time()))
        return self.get(name)  # type: ignore[return-value]

    def get(self, name: str) -> Optional[ModelEntry]:
        with closing(self._conn()) as c:
            r = c.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone()
        return self._row(r) if r else None

    def list(self, role: Optional[str] = None) -> List[ModelEntry]:
        q, args = "SELECT * FROM models", ()
        if role:
            q, args = q + " WHERE role = ?", (role,)
        with closing(self._conn()) as c:
            return [self._row(r) for r in c.execute(q + " ORDER BY created_at", args).fetchall()]

    def active(self, role: str = "chat") -> Optional[ModelEntry]:
        with closing(self._conn()) as c:
            r = c.execute("SELECT * FROM models WHERE role = ? AND status = 'active'", (role,)).fetchone()
        return self._row(r) if r else None

    def promote(self, name: str, force: bool = False, reason: str = "") -> ModelEntry:
        entry = self.get(name)
        if entry is None:
            raise RegistryError(f"unknown model {name}")
        current = self.active(entry.role)
        if current and current.name == name:
            return entry
        if not force:
            new_score = entry.metrics.get(GATE_METRIC)
            if new_score is None:
                raise RegistryError(f"{name} has no measured {GATE_METRIC}; benchmark it first")
            if current is not None:
                old_score = current.metrics.get(GATE_METRIC)
                same_bench = entry.metrics.get("benchmark") == current.metrics.get("benchmark")
                if old_score is not None and same_bench and new_score < old_score:
                    raise RegistryError(f"{name} scores {new_score} < active {current.name} {old_score}")
        now = time.time()
        with closing(self._conn()) as c, c:
            c.execute("UPDATE models SET status = 'retired' WHERE role = ? AND status = 'active'", (entry.role,))
            c.execute("UPDATE models SET status = 'active', promoted_at = ? WHERE name = ?", (now, name))
            c.execute("INSERT INTO promotions (role, from_name, to_name, reason, at) VALUES (?,?,?,?,?)",
                      (entry.role, current.name if current else None, name, reason or ("forced" if force else "gated"),
                       now))
        return self.get(name)  # type: ignore[return-value]

    def demote(self, name: str, reason: str = "failed health check") -> None:
        """Reject a model even if it is active (used when there is nothing to roll back to)."""
        now = time.time()
        with closing(self._conn()) as c, c:
            row = c.execute("SELECT role FROM models WHERE name = ?", (name,)).fetchone()
            c.execute("UPDATE models SET status = 'rejected' WHERE name = ?", (name,))
            if row:
                c.execute("INSERT INTO promotions (role, from_name, to_name, reason, at) VALUES (?,?,?,?,?)",
                          (row["role"], None, name, f"demoted: {reason}", now))  # nothing to roll back to

    def reject(self, name: str) -> None:
        with closing(self._conn()) as c, c:
            c.execute("UPDATE models SET status = 'rejected' WHERE name = ? AND status != 'active'", (name,))

    def rollback(self, role: str = "chat", reason: str = "rollback") -> ModelEntry:
        """Re-activate the model that was active before the current one; reject the current one."""
        with closing(self._conn()) as c:
            last = c.execute("SELECT * FROM promotions WHERE role = ? ORDER BY id DESC LIMIT 1", (role,)).fetchone()
        if last is None or last["from_name"] is None:
            raise RegistryError("nothing to roll back to")
        previous = self.get(last["from_name"])
        if previous is None:
            raise RegistryError(f"previous model {last['from_name']} is no longer registered")
        now = time.time()
        with closing(self._conn()) as c, c:
            c.execute("UPDATE models SET status = 'rejected' WHERE name = ?", (last["to_name"],))
            c.execute("UPDATE models SET status = 'active', promoted_at = ? WHERE name = ?", (now, previous.name))
            c.execute("INSERT INTO promotions (role, from_name, to_name, reason, at) VALUES (?,?,?,?,?)",
                      (role, None, previous.name, reason, now))
        return self.get(previous.name)  # type: ignore[return-value]
