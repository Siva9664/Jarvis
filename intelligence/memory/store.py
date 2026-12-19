"""Hybrid personal memory: BM25 (SQLite FTS5) + embeddings, fused with reciprocal rank fusion.

Memory kinds: episodic (what happened), semantic (facts), procedural (how-to),
preference, project, knowledge (ingested document chunks).

Every record keeps provenance (source, origin device, confidence), a version
counter and a correction history. Deletion erases the text and leaves a
tombstone for the other devices. Only memories with share_scope
"trusted_devices" ever leave this device; the default is "local_only".
"""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from intelligence.memory.embedder import Embedder, HashingEmbedder, normalise
from intelligence.memory.events import LOCAL_ONLY, SHARE_SCOPES, TRUSTED_DEVICES, EventLog
from intelligence.memory.scrub import scrub_secrets

try:  # optional acceleration
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

KINDS = {"episodic", "semantic", "procedural", "preference", "project", "knowledge"}
RRF_K = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    key TEXT,
    content TEXT NOT NULL,
    norm TEXT NOT NULL,
    source TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT '{}',
    confidence REAL NOT NULL DEFAULT 1.0,
    share_scope TEXT NOT NULL DEFAULT 'local_only',
    origin_device TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    deleted_at REAL,
    embedding BLOB,
    embed_model TEXT,
    applied_at REAL,
    applied_from TEXT
);
CREATE INDEX IF NOT EXISTS idx_mem_key ON memories(key) WHERE key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_mem_updated ON memories(updated_at);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(id UNINDEXED, content, tokenize='unicode61');
CREATE TABLE IF NOT EXISTS memory_history (
    memory_id TEXT NOT NULL,
    old_content TEXT NOT NULL,
    reason TEXT,
    changed_at REAL NOT NULL
);
"""


@dataclass
class MemoryRecord:
    id: str
    kind: str
    content: str
    source: str
    key: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    share_scope: str = LOCAL_ONLY
    origin_device: Optional[str] = None
    version: int = 1
    created_at: float = 0.0
    updated_at: float = 0.0
    deleted_at: Optional[float] = None
    score: float = 0.0


def shared_id(key: str) -> str:
    """Two devices that learn the same named fact separately mean the same memory."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"jarvis:memory:{key}").hex


def _pack(vec: List[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack(blob: bytes) -> List[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def _fts_query(text: str) -> str:
    """Quote each token so user text can never inject FTS5 syntax."""
    tokens = [t for t in normalise(text).replace('"', " ").split() if t]
    return " OR ".join(f'"{t}"' for t in tokens[:32])


class HybridMemoryStore:
    def __init__(self, db_path: Path, embedder: Optional[Embedder] = None, device_id: Optional[str] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or HashingEmbedder()
        self.device_id = device_id
        self._lock = threading.RLock()
        with closing(self._conn()) as conn, conn:
            conn.executescript(_SCHEMA)
            have = {r["name"] for r in conn.execute("PRAGMA table_info(memories)")}
            if "share_scope" not in have:
                conn.execute("ALTER TABLE memories RENAME COLUMN sync_scope TO share_scope")
                conn.execute("UPDATE memories SET share_scope = CASE share_scope WHEN 'shared' THEN ? ELSE ? END",
                             (TRUSTED_DEVICES, LOCAL_ONLY))
            for column, sql_type in (("applied_at", "REAL"), ("applied_from", "TEXT")):  # older databases
                if column not in have:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {column} {sql_type}")
            self.events = EventLog(conn, device_id)
            self._log_existing(conn)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # --- writes -------------------------------------------------------------
    def _embed(self, text: str):
        try:
            vec = self.embedder.embed([text])[0]
            return _pack(vec), self.embedder.name
        except Exception:  # noqa: BLE001 - lexical search still works without a vector
            return None, None

    def add(
        self,
        content: str,
        kind: str = "semantic",
        source: str = "user",
        key: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0,
        share_scope: str = LOCAL_ONLY,
        mem_id: Optional[str] = None,
    ) -> str:
        """Store a memory (secrets scrubbed). Exact duplicates return the existing id;
        a known `key` or an existing `mem_id` is treated as a correction of that memory."""
        if kind not in KINDS:
            raise ValueError(f"unknown memory kind '{kind}'")
        if share_scope not in SHARE_SCOPES:
            raise ValueError(f"share_scope must be one of {', '.join(SHARE_SCOPES)}")
        clean = scrub_secrets(content).strip()
        if not clean:
            raise ValueError("empty memory")
        norm = normalise(clean)
        with self._lock:
            if mem_id and self.get(mem_id):
                self.correct(mem_id, clean, reason=f"update via id from {source}")
                return mem_id
            if mem_id and self.get(mem_id, include_deleted=True):
                raise ValueError(f"memory {mem_id} was deleted; ids are not reused")
            if key:
                existing = self.get_by_key(key)
                if existing:
                    self.correct(existing.id, clean, reason=f"update via key from {source}")
                    return self._shared_too(existing, share_scope)
            with closing(self._conn()) as conn:
                dup = conn.execute(
                    "SELECT * FROM memories WHERE norm = ? AND kind = ? AND deleted_at IS NULL", (norm, kind)
                ).fetchone()
            if dup and not mem_id:
                return self._shared_too(self._record(dup), share_scope)
            if not mem_id:
                mem_id = shared_id(key) if key and share_scope == TRUSTED_DEVICES else uuid.uuid4().hex
            now = time.time()
            with closing(self._conn()) as conn, conn:
                self._write(conn, dict(id=mem_id, kind=kind, key=key, content=clean, source=source,
                                       provenance=provenance or {}, confidence=confidence, share_scope=share_scope,
                                       origin_device=self.device_id, created_at=now, updated_at=now))
                self._log(conn, mem_id)
            return mem_id

    def _shared_too(self, rec: MemoryRecord, scope: str) -> str:
        """Known already. If the owner now wants to share it, do that; asking for less does not stop sharing."""
        return self.set_share_scope(rec.id, scope) if scope == TRUSTED_DEVICES else rec.id

    def correct(self, mem_id: str, new_content: str, reason: str = "user correction") -> bool:
        clean = scrub_secrets(new_content).strip()
        with self._lock:
            current = self.get(mem_id)
            if not current or not clean:
                return False
            if clean == current.content:
                return True
            blob, model = self._embed(clean)
            now = time.time()
            with closing(self._conn()) as conn, conn:
                conn.execute(
                    "INSERT INTO memory_history (memory_id, old_content, reason, changed_at) VALUES (?, ?, ?, ?)",
                    (mem_id, current.content, reason, now),
                )
                conn.execute(
                    """UPDATE memories SET content = ?, norm = ?, version = version + 1, updated_at = ?,
                       embedding = ?, embed_model = ?, applied_from = NULL WHERE id = ?""",
                    (clean, normalise(clean), now, blob, model, mem_id),
                )
                conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
                conn.execute("INSERT INTO memories_fts (id, content) VALUES (?, ?)", (mem_id, clean))
                self._log(conn, mem_id)
            return True

    def annotate(self, mem_id: str, **details: Any) -> bool:
        """Add details to a memory. They stay on this device, like everything in `provenance` that is not a source."""
        with self._lock, closing(self._conn()) as conn, conn:
            row = conn.execute("SELECT provenance FROM memories WHERE id = ? AND deleted_at IS NULL", (mem_id,)).fetchone()
            if row is None:
                return False
            conn.execute("UPDATE memories SET provenance = ? WHERE id = ?",
                         (json.dumps({**json.loads(row["provenance"]), **details}), mem_id))
            return True

    def delete(self, mem_id: str) -> bool:
        """Forget: the text is erased here and, if it was shared, on the other devices once they connect."""
        with self._lock, closing(self._conn()) as conn, conn:
            return self._forget(conn, mem_id)

    def _forget(self, conn: sqlite3.Connection, mem_id: str) -> bool:
        cur = conn.execute(
            """UPDATE memories SET content = '', norm = '', embedding = NULL, provenance = '{}', deleted_at = ?,
               updated_at = ?, version = version + 1, applied_from = NULL WHERE id = ? AND deleted_at IS NULL""",
            (time.time(), time.time(), mem_id),
        )
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
        conn.execute("DELETE FROM memory_history WHERE memory_id = ?", (mem_id,))
        if cur.rowcount:
            self._log(conn, mem_id, "forget")
        return cur.rowcount > 0

    def purge(self, retention_days: Dict[str, float]) -> int:
        """Retention policy, e.g. {"episodic": 90}: delete (tombstone) older records of those kinds."""
        n = 0
        now = time.time()
        for kind, days in retention_days.items():
            with closing(self._conn()) as conn:
                ids = [r["id"] for r in conn.execute(
                    "SELECT id FROM memories WHERE kind = ? AND deleted_at IS NULL AND updated_at < ?",
                    (kind, now - days * 86400),
                )]
            n += sum(self.delete(i) for i in ids)
        return n

    # --- reads --------------------------------------------------------------
    def _record(self, row: sqlite3.Row, score: float = 0.0) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"], kind=row["kind"], content=row["content"], source=row["source"], key=row["key"],
            provenance=json.loads(row["provenance"] or "{}"), confidence=row["confidence"],
            share_scope=row["share_scope"], origin_device=row["origin_device"], version=row["version"],
            created_at=row["created_at"], updated_at=row["updated_at"], deleted_at=row["deleted_at"], score=score,
        )

    def get(self, mem_id: str, include_deleted: bool = False) -> Optional[MemoryRecord]:
        with closing(self._conn()) as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        if not row or (row["deleted_at"] and not include_deleted):
            return None
        return self._record(row)

    def get_by_key(self, key: str) -> Optional[MemoryRecord]:
        with closing(self._conn()) as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE key = ? AND deleted_at IS NULL ORDER BY updated_at DESC", (key,)
            ).fetchone()
        return self._record(row) if row else None

    def list(self, kind: Optional[str] = None, limit: int = 100) -> List[MemoryRecord]:
        sql = "SELECT * FROM memories WHERE deleted_at IS NULL"
        args: List[Any] = []
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        args.append(limit)
        with closing(self._conn()) as conn:
            return [self._record(r) for r in conn.execute(sql, args)]

    def history(self, mem_id: str) -> List[Dict[str, Any]]:
        with closing(self._conn()) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT old_content, reason, changed_at FROM memory_history WHERE memory_id = ? ORDER BY changed_at",
                (mem_id,),
            )]

    def search(self, query: str, limit: int = 5, kinds: Optional[Iterable[str]] = None,
               min_score: float = 0.0) -> List[MemoryRecord]:
        """Hybrid retrieval. Score = sum of 1/(RRF_K + rank) over the lexical and vector rankings."""
        kinds = set(kinds) if kinds else None
        fused: Dict[str, float] = {}
        fts = _fts_query(query)
        with closing(self._conn()) as conn:
            if fts:
                try:
                    lexical = [r["id"] for r in conn.execute(
                        "SELECT id FROM memories_fts WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT 50",
                        (fts,),
                    )]
                except sqlite3.OperationalError:
                    lexical = []
                for rank, mid in enumerate(lexical):
                    fused[mid] = fused.get(mid, 0.0) + 1.0 / (RRF_K + rank)
            qblob, qmodel = self._embed(query)
            if qblob is not None:
                rows = conn.execute(
                    "SELECT id, embedding FROM memories WHERE deleted_at IS NULL AND embed_model = ?"
                    " AND embedding IS NOT NULL", (qmodel,),
                ).fetchall()
                if rows:
                    sims = self._cosine(_unpack(qblob), [r["embedding"] for r in rows])
                    order = sorted(range(len(rows)), key=lambda i: sims[i], reverse=True)[:50]
                    for rank, i in enumerate(order):
                        if sims[i] <= 0.05:  # unrelated
                            break
                        fused[rows[i]["id"]] = fused.get(rows[i]["id"], 0.0) + 1.0 / (RRF_K + rank)
            if not fused:
                return []
            placeholders = ",".join("?" * len(fused))
            rows = conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders}) AND deleted_at IS NULL", list(fused)
            ).fetchall()
        hits = [self._record(r, fused[r["id"]] * r["confidence"]) for r in rows if not kinds or r["kind"] in kinds]
        hits = [h for h in hits if h.score >= min_score]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    @staticmethod
    def _cosine(query: List[float], blobs: List[bytes]) -> List[float]:
        if _np is not None:
            q = _np.asarray(query, dtype=_np.float32)
            m = _np.frombuffer(b"".join(blobs), dtype="<f4").reshape(len(blobs), -1)
            if m.shape[1] != q.shape[0]:
                return [0.0] * len(blobs)
            return (m @ q).tolist()  # vectors are L2-normalised
        out = []
        for blob in blobs:
            v = _unpack(blob)
            out.append(sum(a * b for a, b in zip(query, v, strict=True)) if len(v) == len(query) else 0.0)
        return out

    def reindex(self) -> int:
        """Re-embed every record with the current embedder (after an embedding-model change)."""
        n = 0
        for rec in self.list(limit=1_000_000):
            blob, model = self._embed(rec.content)
            if blob is None:
                continue
            with closing(self._conn()) as conn, conn:
                conn.execute("UPDATE memories SET embedding = ?, embed_model = ? WHERE id = ?", (blob, model, rec.id))
            n += 1
        return n

    # --- sharing and sync (rules: intelligence/memory/events.py) -----------------
    def _payload(self, row: Any) -> Dict[str, Any]:
        """What other devices get to see. Provenance can quote other memories, so only harmless fields of it leave."""
        prov = json.loads(row["provenance"] or "{}")
        return {"content": row["content"], "kind": row["kind"], "key": row["key"], "source": row["source"],
                "confidence": row["confidence"], "created_at": row["created_at"],
                "provenance": {k: prov[k] for k in ("source", "external", "validated_at") if k in prov}}

    def _log(self, conn: sqlite3.Connection, mem_id: str, op: str = "set") -> None:
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        self.events.record(conn, mem_id, op, row["share_scope"], self._payload(row) if op == "set" else None)

    def _log_existing(self, conn: sqlite3.Connection) -> None:
        """Shared memories from before there was a log."""
        for row in conn.execute("SELECT * FROM memories WHERE share_scope = ? AND id NOT IN "
                                "(SELECT memory_id FROM memory_events)", (TRUSTED_DEVICES,)).fetchall():
            self._log(conn, row["id"], "forget" if row["deleted_at"] else "set")

    def set_share_scope(self, mem_id: str, scope: str) -> Optional[str]:
        """Share a memory with the owner's other devices, or stop doing so. Returns its id, which can change.

        No longer sharing it removes it from the other devices; this device keeps its own copy."""
        if scope not in SHARE_SCOPES:
            raise ValueError(f"share_scope must be one of {', '.join(SHARE_SCOPES)}")
        with self._lock:
            rec = self.get(mem_id)
            if rec is None or rec.share_scope == scope:
                return rec.id if rec else None
            if scope == LOCAL_ONLY:
                new_id = uuid.uuid4().hex  # the old one is now forgotten everywhere
            else:
                new_id = shared_id(rec.key) if rec.key else mem_id
            history = self.history(mem_id)
            with closing(self._conn()) as conn, conn:
                if new_id != mem_id:
                    self._forget(conn, mem_id)
                self._write(conn, dict(id=new_id, kind=rec.kind, key=rec.key, content=rec.content, source=rec.source,
                                       provenance=rec.provenance, confidence=rec.confidence, share_scope=scope,
                                       origin_device=rec.origin_device, version=rec.version + 1,
                                       created_at=rec.created_at, updated_at=time.time()))
                self._log(conn, new_id)
                if new_id != mem_id:
                    conn.executemany("INSERT INTO memory_history VALUES (?, ?, ?, ?)",
                                     [(new_id, h["old_content"], h["reason"], h["changed_at"]) for h in history])
            return new_id

    def _write(self, conn: sqlite3.Connection, row: Dict[str, Any]) -> None:
        """Put a complete record in place of whatever this device has under that id."""
        blob, model = self._embed(row["content"])
        row = {"deleted_at": None, "applied_from": None, "applied_at": None, **row, "norm": normalise(row["content"]),
               "provenance": json.dumps(row["provenance"]), "embedding": blob, "embed_model": model}
        conn.execute(f"INSERT OR REPLACE INTO memories ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                     list(row.values()))
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (row["id"],))
        conn.execute("INSERT INTO memories_fts (id, content) VALUES (?, ?)", (row["id"], row["content"]))

    def have(self) -> Dict[str, List[int]]:
        with closing(self._conn()) as conn:
            return self.events.have(conn)

    def missing_events(self, have: Any) -> "tuple[List[Dict[str, Any]], bool]":
        """(changes another device lacks, whether there are more). `local_only` memories are never among them."""
        with closing(self._conn()) as conn:
            return self.events.missing(conn, have)

    def apply_events(self, events: List[Any], from_device: str,
                     refuse: Callable[[Dict[str, Any]], bool] = lambda data: False) -> Dict[str, int]:
        """Merge another device's changes. `refuse` looks at each text before it is stored."""
        stats = {"new": 0, "known": 0, "refused": 0, "invalid": 0}

        def unwanted(data: Dict[str, Any]) -> bool:
            return data.get("kind") not in KINDS or scrub_secrets(data["content"]) != data["content"] or refuse(data)

        with self._lock, closing(self._conn()) as conn, conn:
            touched = []
            for event in events:
                mem_id, outcome = self.events.receive(conn, event, unwanted)
                stats[outcome] += 1
                if mem_id and mem_id not in touched:
                    touched.append(mem_id)
            for mem_id in touched:
                self._show(conn, mem_id, from_device)
        return stats

    def _show(self, conn: sqlite3.Connection, mem_id: str, from_device: str) -> None:
        """Make the stored memory what its events say."""
        state = self.events.state(conn, mem_id)
        old = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        if old is not None and old["share_scope"] == LOCAL_ONLY and not old["deleted_at"]:
            return  # another device cannot change or remove what was never shared
        if state.shown is None:
            if state.live or not state.heads:
                return  # its text is still on the way
            now = time.time()
            conn.execute("INSERT INTO memories (id, kind, content, norm, source, share_scope, created_at, updated_at, "
                         "deleted_at, applied_from) VALUES (?, 'semantic', '', '', 'sync', ?, ?, ?, ?, ?) "
                         "ON CONFLICT(id) DO UPDATE SET content = '', norm = '', embedding = NULL, provenance = '{}', "
                         "deleted_at = COALESCE(deleted_at, excluded.deleted_at), updated_at = excluded.updated_at",
                         (mem_id, TRUSTED_DEVICES, now, now, now, from_device))
            conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
            conn.execute("DELETE FROM memory_history WHERE memory_id = ?", (mem_id,))
            return
        data = json.loads(state.shown["data"])
        content = data["content"].strip()
        if old is not None and not old["deleted_at"]:
            if old["content"] == content:
                return
            conn.execute("INSERT INTO memory_history VALUES (?, ?, ?, ?)",
                         (mem_id, old["content"], f"changed on {state.shown['device']}", time.time()))
        prov, now = data.get("provenance"), time.time()
        created, confidence = data.get("created_at"), data.get("confidence")
        self._write(conn, dict(
            id=mem_id, kind=data["kind"], key=str(data["key"]) if data.get("key") else None, content=content,
            source=str(data.get("source") or "sync"),
            provenance={**(prov if isinstance(prov, dict) else {}), "synced_from": from_device},
            confidence=float(confidence) if isinstance(confidence, (int, float)) else 1.0,
            share_scope=TRUSTED_DEVICES, origin_device=state.shown["device"],
            version=(old["version"] if old is not None else 0) + 1,
            created_at=float(created) if isinstance(created, (int, float)) else now,
            updated_at=int(state.shown["hlc"].split("-")[0]) / 1000, applied_at=now, applied_from=from_device))

    def conflicts(self) -> List[Dict[str, Any]]:
        """Memories that were changed on two devices without either knowing of the other change."""
        out = []
        with closing(self._conn()) as conn:
            ids = [r[0] for r in conn.execute("SELECT memory_id FROM memory_events WHERE data IS NOT NULL "
                                              "GROUP BY memory_id HAVING COUNT(*) > 1")]
            for mem_id in ids:
                state = self.events.state(conn, mem_id)
                if not state.conflict:
                    continue
                versions: Dict[str, Dict[str, Any]] = {}
                for r in state.live:
                    if r["data"]:
                        data = json.loads(r["data"])
                        versions.setdefault(data["content"].strip(), {
                            "content": data["content"].strip(), "device": r["device"], "shown": r is state.shown,
                            "changed_at": int(r["hlc"].split("-")[0]) / 1000})
                out.append({"memory_id": mem_id, "versions": list(versions.values())})
        return out

    def resolve(self, mem_id: str, content: str) -> bool:
        """The owner decided what is right. Counts as an edit made with knowledge of every version."""
        clean = scrub_secrets(content).strip()
        with self._lock:
            rec = self.get(mem_id)
            if rec is None or not clean:
                return False
            if clean != rec.content:
                return self.correct(mem_id, clean, reason="conflict resolved")
            with closing(self._conn()) as conn, conn:
                self._log(conn, mem_id)
            return True
