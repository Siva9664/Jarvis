"""One-time pairing between two JARVIS nodes.

Flow (no server involved):
1. Node A creates an offer: a random secret + its public identity, valid 5 min.
   A shows it as a QR code (full secret) or as an 8-character code.
2. Node B sends A a PairRequest containing B's public identity and an HMAC
   proof = HMAC-SHA256(secret, canonical(B identity) || A device_id).
3. A checks the proof in constant time, enforces expiry, single use and an
   attempt limit, verifies B's signature over the request (proof of key
   possession), then trusts B with the scopes the owner chose.
4. A answers with a confirmation MAC = HMAC(secret, "confirm" || A identity ||
   B device_id). B trusts A only if the confirmation verifies, so an attacker
   who substituted its own identity for A's (the short-code flow learns A's
   identity over the LAN) is detected before any trust is granted.

Both screens can also show `short_auth_string(A, B)`, six digits derived from
both public keys, for the owner to compare.

The secret never travels on the wire, so an observer on the LAN cannot replay
or redirect it, and a guessed code burns one of a few attempts.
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
from security.identity import DeviceIdentity, PublicIdentity, fingerprint, verify_signature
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


def make_confirmation(code: str, issuer: PublicIdentity, joiner_device_id: str) -> str:
    msg = b"confirm|" + canonical(issuer.to_dict()) + joiner_device_id.encode()
    return hmac.new(code.upper().encode(), msg, hashlib.sha256).hexdigest()


def pair_request_message(joiner: PublicIdentity, issuer_device_id: str, proof: str) -> bytes:
    """Bytes the joiner signs so the issuer knows the joiner holds its private key."""
    return b"jarvis-pair|" + canonical(joiner.to_dict()) + b"|" + issuer_device_id.encode() + b"|" + proof.encode()


def short_auth_string(a: PublicIdentity, b: PublicIdentity) -> str:
    """Six digits both devices display; equal only if each holds the other's real keys."""
    keys = sorted([a.signing_key, b.signing_key])
    digest = hashlib.sha256(("|".join(keys)).encode()).digest()
    return f"{int.from_bytes(digest[:4], 'big') % 1_000_000:06d}"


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

    def accept(self, joiner_dict: dict, proof: str, address: Optional[str] = None,
               signature: Optional[str] = None) -> TrustedPeer:
        """Validate a joiner's request against any live offer. Raises PairingError."""
        return self.accept_request(joiner_dict, proof, signature, address, require_signature=False)[0]

    def accept_request(self, joiner_dict: dict, proof: str, signature: Optional[str], address: Optional[str] = None,
                       require_signature: bool = True) -> "tuple[TrustedPeer, str]":
        """Network pairing: verify proof and signature, trust the joiner, return (peer, confirmation)."""
        try:
            joiner = PublicIdentity.from_dict(joiner_dict)
        except Exception as exc:  # noqa: BLE001
            raise PairingError(f"invalid identity: {exc}") from exc
        if joiner.device_id == self.identity.device_id:
            raise PairingError("cannot pair with self")
        if signature is not None or require_signature:
            msg = pair_request_message(joiner, self.identity.device_id, str(proof))
            if not isinstance(signature, str) or not verify_signature(joiner.signing_key, signature, msg):
                raise PairingError("pair request is not signed by the joiner's key")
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
        try:
            peer = self.trust.add(joiner, offer.scopes, address=address)
        except PermissionError as exc:
            raise PairingError(str(exc)) from exc
        return peer, make_confirmation(offer.code, self.identity.public, joiner.device_id)

    def build_request(self, code: str, issuer: PublicIdentity) -> dict:
        """Joiner side: the signed pair request to send to the issuer."""
        proof = make_proof(code, self.identity.public, issuer.device_id)
        return {
            "joiner": self.identity.public.to_dict(),
            "proof": proof,
            "signature": self.identity.sign(pair_request_message(self.identity.public, issuer.device_id, proof)),
        }

    def complete_as_joiner(self, offer_payload: dict, granted_scopes: Optional[Set[Scope]] = None,
                           code: Optional[str] = None, confirmation: Optional[str] = None) -> TrustedPeer:
        """Joiner side: trust the issuer once it has accepted us.

        With `code`, the issuer's `confirmation` must verify (required for the
        short-code flow, where the issuer identity arrived over the network).
        Without `code`, the identity must have come from a scanned QR code.
        """
        issuer = PublicIdentity.from_dict(offer_payload["issuer"])
        if code is not None:
            expected = make_confirmation(code, issuer, self.identity.device_id)
            if not isinstance(confirmation, str) or not hmac.compare_digest(expected, confirmation):
                raise PairingError("issuer could not prove it knows the pairing code")
        try:
            return self.trust.add(issuer, set(granted_scopes or DEFAULT_PEER_SCOPES),
                                  address=offer_payload.get("address"))
        except PermissionError as exc:
            raise PairingError(str(exc)) from exc
