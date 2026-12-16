"""One-time pairing between two JARVIS nodes.

Flow (no server involved):
1. Node A creates an offer: a random secret + its public identity, valid 5 min.
   A shows it as a QR code (full secret) or as an 8-character code.
2. Node B sends A a PairRequest containing B's public identity and an HMAC
   proof = HMAC-SHA256(secret, canonical(B identity) || A device_id).
3. A checks the proof in constant time, enforces expiry, single use and an
   attempt limit, then trusts B with the scopes the owner chose. B trusts A.

The secret never travels in the request, so an observer on the LAN cannot
replay or redirect it, and a guessed code burns one of a few attempts.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Set

from security.envelope import canonical
from security.identity import DeviceIdentity, PublicIdentity, fingerprint
from security.scopes import DEFAULT_PEER_SCOPES, Scope
from security.trust import TrustedPeer, TrustStore

OFFER_TTL_SECONDS = 300
MAX_ATTEMPTS = 5
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # no 0/O, 1/I/L, U


class PairingError(PermissionError):
    pass


@dataclass
class PairingOffer:
    code: str
    issuer: PublicIdentity
    expires_at: float
    scopes: Set[Scope]
    attempts: int = 0
    used: bool = False

    def qr_payload(self, address: Optional[str] = None) -> dict:
        return {
            "jarvis_pair": 1,
            "code": self.code,
            "issuer": self.issuer.to_dict(),
            "fingerprint": fingerprint(self.issuer.signing_key),
            "address": address,
            "expires_at": self.expires_at,
        }


def make_proof(code: str, joiner: PublicIdentity, issuer_device_id: str) -> str:
    msg = canonical(joiner.to_dict()) + issuer_device_id.encode()
    return hmac.new(code.upper().encode(), msg, hashlib.sha256).hexdigest()


class PairingManager:
    def __init__(self, identity: DeviceIdentity, trust: TrustStore):
        self.identity = identity
        self.trust = trust
        self._offers: Dict[str, PairingOffer] = {}
        self._lock = threading.Lock()

    def create_offer(self, scopes: Optional[Set[Scope]] = None, ttl: int = OFFER_TTL_SECONDS) -> PairingOffer:
        code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(8))
        offer = PairingOffer(code, self.identity.public, time.time() + ttl, set(scopes or DEFAULT_PEER_SCOPES))
        with self._lock:
            self._purge()
            self._offers[code] = offer
        return offer

    def _purge(self) -> None:
        now = time.time()
        for code in [c for c, o in self._offers.items() if o.used or o.expires_at < now]:
            self._offers.pop(code, None)

    def accept(self, joiner_dict: dict, proof: str, address: Optional[str] = None) -> TrustedPeer:
        """Validate a joiner's request against any live offer. Raises PairingError."""
        try:
            joiner = PublicIdentity.from_dict(joiner_dict)
        except Exception as exc:  # noqa: BLE001
            raise PairingError(f"invalid identity: {exc}") from exc
        if joiner.device_id == self.identity.device_id:
            raise PairingError("cannot pair with self")
        with self._lock:
            self._purge()
            for offer in self._offers.values():
                expected = make_proof(offer.code, joiner, self.identity.device_id)
                if hmac.compare_digest(expected, str(proof)):
                    offer.used = True
                    break
            else:
                # Every live offer pays for a failed attempt, so brute force burns them out.
                for offer in self._offers.values():
                    offer.attempts += 1
                    if offer.attempts >= MAX_ATTEMPTS:
                        offer.used = True
                raise PairingError("invalid or expired pairing code")
        return self.trust.add(joiner, offer.scopes, address=address)

    def complete_as_joiner(self, offer_payload: dict, granted_scopes: Optional[Set[Scope]] = None) -> TrustedPeer:
        """Joiner side: trust the issuer from a scanned QR payload once A has accepted us."""
        issuer = PublicIdentity.from_dict(offer_payload["issuer"])
        return self.trust.add(issuer, set(granted_scopes or DEFAULT_PEER_SCOPES), address=offer_payload.get("address"))
