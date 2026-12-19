"""Hybrid personal memory: BM25 (SQLite FTS5) + embeddings, fused with reciprocal rank fusion.

Memory kinds: episodic (what happened), semantic (facts), procedural (how-to),
preference, project, knowledge (ingested document chunks).

Every record keeps provenance (source, origin device, confidence), a version
counter and a correction history. Deletion writes a tombstone so it can be
propagated to other devices. Only records with sync_scope="shared" are ever
exported for sync; everything is private by default.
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
from typing import Any, Dict, Iterable, List, Optional

from intelligence.memory.embedder import Embedder, HashingEmbedder, normalise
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
    sync_scope TEXT NOT NULL DEFAULT 'private',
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
    sync_scope: str = "private"
    origin_device: Optional[str] = None
    version: int = 1
    created_at: float = 0.0
    updated_at: float = 0.0
    deleted_at: Optional[float] = None
    score: float = 0.0

    def to_sync_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "key": self.key, "content": self.content, "source": self.source,
            "provenance": self.provenance, "confidence": self.confidence, "origin_device": self.origin_device,
            "version": self.version, "created_at": self.created_at, "updated_at": self.updated_at,
            "deleted_at": self.deleted_at,
        }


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
            for column, sql_type in (("applied_at", "REAL"), ("applied_from", "TEXT")):  # older databases
                if column not in have:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {column} {sql_type}")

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
        sync_scope: str = "private",
        mem_id: Optional[str] = None,
    ) -> str:
        """Store a memory (secrets scrubbed). Exact duplicates return the existing id;
        a known `key` or an existing `mem_id` is treated as a correction of that memory."""
        if kind not in KINDS:
            raise ValueError(f"unknown memory kind '{kind}'")
        if sync_scope not in ("private", "shared"):
            raise ValueError("sync_scope must be 'private' or 'shared'")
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
                    return existing.id
            with closing(self._conn()) as conn:
                dup = conn.execute(
                    "SELECT id FROM memories WHERE norm = ? AND kind = ? AND deleted_at IS NULL", (norm, kind)
                ).fetchone()
            if dup and not mem_id:
                return dup["id"]
            mem_id = mem_id or uuid.uuid4().hex
            now = time.time()
            blob, model = self._embed(clean)
            with closing(self._conn()) as conn, conn:
                conn.execute(
                    """INSERT INTO memories (id, kind, key, content, norm, source, provenance, confidence, sync_scope,
                       origin_device, created_at, updated_at, embedding, embed_model)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (mem_id, kind, key, clean, norm, source, json.dumps(provenance or {}), confidence, sync_scope,
                     self.device_id, now, now, blob, model),
                )
                conn.execute("INSERT INTO memories_fts (id, content) VALUES (?, ?)", (mem_id, clean))
            return mem_id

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
            return True

    def delete(self, mem_id: str) -> bool:
        """Tombstone: content and vectors are erased; the id + time remain for sync."""
        with self._lock, closing(self._conn()) as conn, conn:
            cur = conn.execute(
                """UPDATE memories SET content = '', norm = '', embedding = NULL, deleted_at = ?, updated_at = ?,
                   version = version + 1, applied_from = NULL WHERE id = ? AND deleted_at IS NULL""",
                (time.time(), time.time(), mem_id),
            )
            conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
            conn.execute("DELETE FROM memory_history WHERE memory_id = ?", (mem_id,))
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
            sync_scope=row["sync_scope"], origin_device=row["origin_device"], version=row["version"],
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

    # --- sync ---------------------------------------------------------------
    def export_changes(self, since: float = 0.0, to_device: Optional[str] = None) -> List[Dict[str, Any]]:
        """Shared records (and their tombstones) changed or received after `since`. Private records never leave.

        Received counts too: a record that reached us late from device B must still go on to device C.
        What `to_device` itself sent us, unchanged since, is not echoed back to it."""
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE sync_scope = 'shared' AND MAX(updated_at, COALESCE(applied_at, 0)) > ? "
                "AND (applied_from IS NULL OR applied_from != ?) ORDER BY updated_at", (since, to_device or "")
            ).fetchall()
        return [self._record(r).to_sync_dict() for r in rows]

    def apply_changes(self, records: List[Dict[str, Any]], from_device: str) -> Dict[str, int]:
        """Merge a peer's changes. Last writer wins on (updated_at, version); tombstones propagate.

        Incoming content is scrubbed again: a peer is trusted, its data is still checked.
        """
        stats = {"applied": 0, "skipped": 0, "deleted": 0}
        for rec in records:
            try:
                mem_id = str(rec["id"])
                incoming_ts = float(rec["updated_at"])
                incoming_version = int(rec.get("version", 1))
            except (KeyError, TypeError, ValueError):
                stats["skipped"] += 1
                continue
            local = self.get(mem_id, include_deleted=True)
            # Content is the last tie-breaker, so two devices always settle on the same winner.
            if local and (local.updated_at, local.version, local.content) >= (
                    incoming_ts, incoming_version, str(rec.get("content") or "")):
                stats["skipped"] += 1
                continue
            with self._lock:
                if rec.get("deleted_at"):
                    if local:
                        self.delete(mem_id)
                    with closing(self._conn()) as conn, conn:
                        conn.execute(
                            """INSERT INTO memories (id, kind, content, norm, source, sync_scope, origin_device,
                               version, created_at, updated_at, deleted_at, applied_at, applied_from)
                               VALUES (?, ?, '', '', ?, 'shared', ?, ?, ?, ?, ?, ?, ?)
                               ON CONFLICT(id) DO UPDATE SET deleted_at = excluded.deleted_at,
                               updated_at = excluded.updated_at, version = excluded.version,
                               applied_at = excluded.applied_at, applied_from = excluded.applied_from""",
                            (mem_id, rec.get("kind", "semantic"), rec.get("source", "sync"), from_device,
                             incoming_version, float(rec.get("created_at", incoming_ts)), incoming_ts,
                             float(rec["deleted_at"]), time.time(), from_device),
                        )
                    stats["deleted"] += 1
                    continue
                kind = rec.get("kind", "semantic")
                if kind not in KINDS:
                    stats["skipped"] += 1
                    continue
                clean = scrub_secrets(str(rec.get("content", ""))).strip()
                if not clean:
                    stats["skipped"] += 1
                    continue
                blob, model = self._embed(clean)
                prov = dict(rec.get("provenance") or {}, synced_from=from_device)
                with closing(self._conn()) as conn, conn:
                    if local and not local.deleted_at and local.content != clean:
                        conn.execute("INSERT INTO memory_history VALUES (?, ?, ?, ?)",
                                     (mem_id, local.content, f"replaced by a newer edit on {from_device}", time.time()))
                    conn.execute(
                        """INSERT INTO memories (id, kind, key, content, norm, source, provenance, confidence,
                           sync_scope, origin_device, version, created_at, updated_at, embedding, embed_model, applied_at,
                           applied_from)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'shared', ?, ?, ?, ?, ?, ?, ?, ?)
                           ON CONFLICT(id) DO UPDATE SET content = excluded.content, norm = excluded.norm,
                           key = excluded.key, provenance = excluded.provenance, confidence = excluded.confidence,
                           version = excluded.version, updated_at = excluded.updated_at,
                           embedding = excluded.embedding, embed_model = excluded.embed_model, deleted_at = NULL,
                           applied_at = excluded.applied_at, applied_from = excluded.applied_from""",
                        (mem_id, kind, rec.get("key"), clean, normalise(clean), rec.get("source", "sync"),
                         json.dumps(prov), float(rec.get("confidence", 1.0)), rec.get("origin_device") or from_device,
                         incoming_version, float(rec.get("created_at", incoming_ts)), incoming_ts, blob, model,
                         time.time(), from_device),
                    )
                    conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
                    conn.execute("INSERT INTO memories_fts (id, content) VALUES (?, ?)", (mem_id, clean))
                stats["applied"] += 1
        return stats
