"""One-time pairing between two JARVIS nodes.

Flow, over a TLS connection (no server involved):
1. Node A shows an 8-character code (or a QR code with the code and A's identity), valid 5 minutes.
2. B connects to A and both run SPAKE2 with the code as password (`spake2` package, the protocol used by
   magic-wormhole). Someone listening learns nothing about the code, and someone in the middle gets one guess per
   attempt. A stops after a few attempts.
3. Each side proves that it derived the same key, over everything exchanged: both identities, both certificates and
   both SPAKE2 messages. An attacker who swapped a certificate is therefore detected by both.
4. B also signs that text, proving it holds the key of its certificate. Then each stores the other's certificate.

Both screens can also show `short_auth_string(A, B)`, six digits derived from both public keys, for the owner to
compare.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Set

from spake2 import SPAKE2_A, SPAKE2_B, SPAKEError

from security.identity import DeviceIdentity, PublicIdentity, b64d, b64e, fingerprint, verify_signature
from security.scopes import DEFAULT_PEER_SCOPES, Scope
from security.tls import TLSIdentityError, certificate_pem, signing_key_of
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

    def qr_payload(self, address: Optional[str] = None) -> dict:
        return {
            "jarvis_pair": 2,
            "code": self.code,
            "issuer": self.issuer.to_dict(),
            "fingerprint": fingerprint(self.issuer.signing_key),
            "address": address,
            "expires_at": self.expires_at,
        }


@dataclass
class PairSession:
    """One running attempt, on either side."""
    other: PublicIdentity
    other_certificate: str
    key: bytes
    transcript: bytes
    offer: Optional[PairingOffer] = None

    def mac(self, role: str) -> str:
        return hmac.new(self.key, role.encode() + b"|" + self.transcript, hashlib.sha256).hexdigest()

    def check(self, role: str, mac: Any) -> bool:
        return isinstance(mac, str) and hmac.compare_digest(self.mac(role), mac)


def short_auth_string(a: PublicIdentity, b: PublicIdentity) -> str:
    """Six digits both devices display; equal only if each holds the other's real keys."""
    keys = sorted([a.signing_key, b.signing_key])
    digest = hashlib.sha256(("|".join(keys)).encode()).digest()
    return f"{int.from_bytes(digest[:4], 'big') % 1_000_000:06d}"


def _transcript(joiner: PublicIdentity, joiner_cert: str, issuer: PublicIdentity, issuer_cert: str,
                joiner_msg: str, issuer_msg: str) -> bytes:
    return json.dumps(["jarvis-pair-v2", joiner.to_dict(), joiner_cert, issuer.to_dict(), issuer_cert, joiner_msg,
                       issuer_msg], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _identity(data: Any, certificate: Any) -> PublicIdentity:
    """The identity a device claims, if it matches its certificate."""
    try:
        ident = PublicIdentity.from_dict(data)
        if signing_key_of(certificate) != ident.signing_key:
            raise PairingError("the certificate belongs to a different device")
        return ident
    except (TLSIdentityError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise PairingError(f"invalid identity: {exc}") from exc


class PairingManager:
    def __init__(self, identity: DeviceIdentity, trust: TrustStore):
        self.identity = identity
        self.trust = trust
        self.certificate = certificate_pem(identity)
        self._offer: Optional[PairingOffer] = None
        self._lock = threading.Lock()

    def create_offer(self, scopes: Optional[Set[Scope]] = None, ttl: int = OFFER_TTL_SECONDS) -> PairingOffer:
        """Show a new code. An earlier code stops working."""
        code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(8))
        with self._lock:
            self._offer = PairingOffer(code, self.identity.public, time.time() + ttl,
                                       set(scopes or DEFAULT_PEER_SCOPES))
            return self._offer

    # --- the device that shows the code --------------------------------------------------------
    def respond(self, start: Dict[str, Any]) -> "tuple[PairSession, Dict[str, Any]]":
        """First message from a joiner -> (session, reply). Each call uses up one attempt."""
        joiner = _identity(start.get("identity"), start.get("certificate"))
        if joiner.device_id == self.identity.device_id:
            raise PairingError("cannot pair with self")
        with self._lock:
            offer = self._offer
            if offer is None or offer.expires_at < time.time() or offer.attempts >= MAX_ATTEMPTS:
                self._offer = None
                raise PairingError("no valid pairing code")
            offer.attempts += 1
        me = self.identity.public
        pake = SPAKE2_B(offer.code.encode(), idA=joiner.device_id.encode(), idB=me.device_id.encode())
        mine = b64e(pake.start())
        key = _finish(pake, start.get("pake"))
        transcript = _transcript(joiner, start["certificate"], me, self.certificate, start["pake"], mine)
        return PairSession(joiner, start["certificate"], key, transcript, offer), {"identity": me.to_dict(),
                                                                                  "pake": mine}

    def accept(self, session: PairSession, confirm: Dict[str, Any]) -> "tuple[TrustedPeer, Dict[str, Any]]":
        """The joiner proved the code: trust it, once. Returns (peer, our own proof)."""
        offer, joiner = session.offer, session.other
        if not session.check("joiner", confirm.get("mac")):
            raise PairingError("wrong pairing code")
        if not verify_signature(joiner.signing_key, str(confirm.get("signature")), session.transcript):
            raise PairingError("the pairing request is not signed by the joiner's key")
        with self._lock:
            if offer is None or self._offer is not offer or offer.expires_at < time.time():
                raise PairingError("the pairing code was already used or has expired")
            self._offer = None
        peer = self._trust(joiner, offer.scopes, session.other_certificate)
        return peer, {"mac": session.mac("issuer"), "granted_scopes": sorted(s.value for s in peer.scopes)}

    # --- the device where the code is typed -------------------------------------------------------
    def start(self, code: str, issuer_key: str) -> "tuple[SPAKE2_A, Dict[str, Any]]":
        """`issuer_key` is the key of the certificate seen on the connection."""
        from security.identity import device_id_for

        pake = SPAKE2_A(code.strip().upper().encode(), idA=self.identity.device_id.encode(),
                        idB=device_id_for(issuer_key).encode())
        return pake, {"identity": self.identity.public.to_dict(), "certificate": self.certificate,
                      "pake": b64e(pake.start())}

    def confirm(self, pake: SPAKE2_A, sent: Dict[str, Any], reply: Dict[str, Any],
                issuer_certificate: str) -> "tuple[PairSession, Dict[str, Any]]":
        issuer = _identity(reply.get("identity"), issuer_certificate)
        key = _finish(pake, reply.get("pake"))
        transcript = _transcript(self.identity.public, self.certificate, issuer, issuer_certificate, sent["pake"],
                                 reply["pake"])
        session = PairSession(issuer, issuer_certificate, key, transcript)
        return session, {"mac": session.mac("joiner"), "signature": self.identity.sign(transcript)}

    def complete(self, session: PairSession, accepted: Dict[str, Any], address: Optional[str] = None) -> TrustedPeer:
        """Trust the issuer, once it has proved that it knows the code too."""
        if not session.check("issuer", accepted.get("mac")):
            raise PairingError("the other device could not prove it knows the pairing code")
        return self._trust(session.other, DEFAULT_PEER_SCOPES, session.other_certificate, address)

    def _trust(self, ident: PublicIdentity, scopes: Set[Scope], certificate: str,
               address: Optional[str] = None) -> TrustedPeer:
        try:
            return self.trust.add(ident, set(scopes), address=address, certificate=certificate)
        except PermissionError as exc:
            raise PairingError(str(exc)) from exc


def _finish(pake: Any, message: Any) -> bytes:
    try:
        return pake.finish(b64d(message))
    except (SPAKEError, ValueError, TypeError, AssertionError) as exc:
        raise PairingError("invalid pairing message") from exc
