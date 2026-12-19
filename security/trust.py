"""Trusted-device registry with scopes and revocation.

SQLite-backed so every platform (including Android via Chaquopy/Termux and
desktop) can use it. Revocation is a tombstone, never a delete: a revoked
device stays revoked even if a stale copy of its record is re-imported.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

from security.identity import PublicIdentity
from security.scopes import Scope, parse_scopes

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trusted_peers (
    device_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    signing_key TEXT NOT NULL,
    exchange_key TEXT NOT NULL,
    scopes TEXT NOT NULL,
    paired_at REAL NOT NULL,
    revoked_at REAL,
    last_seen REAL,
    address TEXT,
    certificate TEXT
);
"""


@dataclass
class TrustedPeer:
    identity: PublicIdentity
    scopes: Set[Scope] = field(default_factory=set)
    paired_at: float = 0.0
    revoked_at: Optional[float] = None
    last_seen: Optional[float] = None
    address: Optional[str] = None
    certificate: Optional[str] = None  # PEM; the only certificate accepted from this device

    @property
    def device_id(self) -> str:
        return self.identity.device_id

    @property
    def revoked(self) -> bool:
        return self.revoked_at is not None

    def has_scope(self, scope: Scope) -> bool:
        return not self.revoked and (scope in self.scopes or Scope.ADMIN in self.scopes)


class TrustStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as conn, conn:
            conn.executescript(_SCHEMA)
            if "certificate" not in {r["name"] for r in conn.execute("PRAGMA table_info(trusted_peers)")}:
                conn.execute("ALTER TABLE trusted_peers ADD COLUMN certificate TEXT")  # paired before TLS: pair again

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, identity: PublicIdentity, scopes: Set[Scope], address: Optional[str] = None,
            certificate: Optional[str] = None) -> TrustedPeer:
        """Trust a peer. Re-pairing a revoked device is refused: revoke is final.

        Re-pairing a known device may change its name, scopes and address, but
        never its keys: a different exchange key would let a later pairing
        silently take over its identity. Unpair (revoke) first.
        """
        existing = self.get(identity.device_id, include_revoked=True)
        if existing and existing.revoked:
            raise PermissionError(f"Device {identity.device_id} was revoked; it cannot be re-paired.")
        if existing and existing.identity.exchange_key != identity.exchange_key:
            raise PermissionError(f"Device {identity.device_id} presented a different exchange key; refusing.")
        now = time.time()
        with closing(self._conn()) as conn, conn:
            conn.execute(
                """
                INSERT INTO trusted_peers (device_id, name, signing_key, exchange_key, scopes, paired_at, address,
                                           certificate)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    name = excluded.name,
                    scopes = excluded.scopes, address = COALESCE(excluded.address, trusted_peers.address),
                    certificate = COALESCE(excluded.certificate, trusted_peers.certificate)
                """,
                (
                    identity.device_id,
                    identity.name,
                    identity.signing_key,
                    identity.exchange_key,
                    json.dumps(sorted(s.value for s in scopes)),
                    now,
                    address,
                    certificate,
                ),
            )
        return self.get(identity.device_id)  # type: ignore[return-value]

    def get(self, device_id: str, include_revoked: bool = False) -> Optional[TrustedPeer]:
        with closing(self._conn()) as conn:
            row = conn.execute("SELECT * FROM trusted_peers WHERE device_id = ?", (device_id,)).fetchone()
        if not row:
            return None
        peer = self._row(row)
        if peer.revoked and not include_revoked:
            return None
        return peer

    def list(self, include_revoked: bool = False) -> List[TrustedPeer]:
        with closing(self._conn()) as conn:
            rows = conn.execute("SELECT * FROM trusted_peers ORDER BY paired_at").fetchall()
        peers = [self._row(r) for r in rows]
        return [p for p in peers if include_revoked or not p.revoked]

    def revoke(self, device_id: str) -> bool:
        with closing(self._conn()) as conn, conn:
            cur = conn.execute(
                "UPDATE trusted_peers SET revoked_at = ?, scopes = '[]' WHERE device_id = ? AND revoked_at IS NULL",
                (time.time(), device_id),
            )
            return cur.rowcount > 0

    def set_scopes(self, device_id: str, scopes: Set[Scope]) -> bool:
        with closing(self._conn()) as conn, conn:
            cur = conn.execute(
                "UPDATE trusted_peers SET scopes = ? WHERE device_id = ? AND revoked_at IS NULL",
                (json.dumps(sorted(s.value for s in scopes)), device_id),
            )
            return cur.rowcount > 0

    def touch(self, device_id: str, address: Optional[str] = None) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute(
                "UPDATE trusted_peers SET last_seen = ?, address = COALESCE(?, address) WHERE device_id = ?",
                (time.time(), address, device_id),
            )

    @staticmethod
    def _row(row: sqlite3.Row) -> TrustedPeer:
        ident = PublicIdentity(row["device_id"], row["name"], row["signing_key"], row["exchange_key"])
        return TrustedPeer(
            identity=ident,
            scopes=parse_scopes(json.loads(row["scopes"])),
            paired_at=row["paired_at"],
            revoked_at=row["revoked_at"],
            last_seen=row["last_seen"],
            address=row["address"],
            certificate=row["certificate"],
        )
