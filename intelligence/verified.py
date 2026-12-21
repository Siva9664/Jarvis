"""What each model really managed on this device: the results of `jarvis-node bench --quick`.

A model is used only for kinds of work it passed here (`KINDS`). A result belongs to one exact model file: if Ollama
updates the tag, or the checks themselves change, the model has to be checked again.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional

BENCH_VERSION = 1  # raise it when the tasks or their scoring change: older results then no longer count
KINDS = ("classify", "classify_tamil", "chat", "tools", "summarize", "propose_patch")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS quick_bench (id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, fingerprint TEXT,
    version INTEGER NOT NULL, device_id TEXT, at REAL NOT NULL, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS full_eval (model TEXT NOT NULL, fingerprint TEXT, benchmark TEXT NOT NULL, at REAL NOT NULL,
    result TEXT NOT NULL, PRIMARY KEY (model, benchmark));
"""


class VerifiedModels:
    def __init__(self, path: Path):
        self.path = Path(path)
        with closing(self._open()) as c, c:
            c.executescript(_SCHEMA)
        if os.name == "posix":
            os.chmod(self.path, 0o600)

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, model: str, fingerprint: Optional[str], result: Dict[str, Any], device_id: Optional[str] = None) -> None:
        """`model` is "backend:name". `result` needs "passed": the kinds of work it may be used for."""
        unknown = set(result["passed"]) - set(KINDS)
        if unknown:
            raise ValueError(f"unknown kinds of work: {sorted(unknown)}")
        with closing(self._open()) as c, c:
            c.execute("INSERT INTO quick_bench (model, fingerprint, version, device_id, at, result) VALUES (?,?,?,?,?,?)",
                      (model, fingerprint, BENCH_VERSION, device_id, time.time(), json.dumps(result, ensure_ascii=False)))

    def latest(self) -> Dict[str, Dict[str, Any]]:
        """{model: newest result}, also of files that have changed since."""
        with closing(self._open()) as c:
            rows = c.execute("SELECT * FROM quick_bench WHERE version = ? ORDER BY id", (BENCH_VERSION,)).fetchall()
        return {r["model"]: {**json.loads(r["result"]), "fingerprint": r["fingerprint"], "device_id": r["device_id"],
                             "at": r["at"]} for r in rows}

    def results(self, fingerprints: Dict[str, Optional[str]]) -> Dict[str, Dict[str, Any]]:
        """Results that count for the model files that are here now: {"backend:name": fingerprint}."""
        return {model: found for model, found in self.latest().items()
                if model in fingerprints and fingerprints[model] == found["fingerprint"]}

    def stamp(self) -> int:
        """Changes with every new result, also one saved by another process."""
        with closing(self._open()) as c:
            return c.execute("SELECT COALESCE(MAX(id), 0) FROM quick_bench").fetchone()[0]

    # --- the long evaluation (model_lab), needed before a model of the owner's own making is activated ---------------
    def save_full(self, model: str, fingerprint: Optional[str], result: Dict[str, Any]) -> None:
        with closing(self._open()) as c, c:
            c.execute("INSERT OR REPLACE INTO full_eval VALUES (?,?,?,?,?)",
                      (model, fingerprint, result["benchmark"], time.time(), json.dumps(result, ensure_ascii=False)))

    def full(self, model: str, fingerprint: Optional[str]) -> Dict[str, Dict[str, Any]]:
        """{benchmark: result} of this exact file."""
        with closing(self._open()) as c:
            return {r["benchmark"]: {**json.loads(r["result"]), "at": r["at"]} for r in c.execute(
                "SELECT * FROM full_eval WHERE model = ? AND fingerprint IS ? ORDER BY at", (model, fingerprint)).fetchall()}

    def history(self, model: str) -> List[Dict[str, Any]]:
        with closing(self._open()) as c:
            return [{**json.loads(r["result"]), "at": r["at"], "version": r["version"]} for r in
                    c.execute("SELECT * FROM quick_bench WHERE model = ? ORDER BY id DESC", (model,)).fetchall()]
