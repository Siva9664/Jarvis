"""Signed, optionally encrypted, replay-protected message envelopes.

Wire format (JSON):

    {"v": 1, "type": "...", "from": <device_id>, "to": <device_id|null>,
     "ts": <unix seconds>, "nonce": <hex>, "body": {...}            # plaintext
       or "enc": {"epk": <x25519 ephemeral pub>, "n": <nonce>, "ct": <ciphertext>},
     "sig": <Ed25519 signature over canonical JSON of every other field>}

Encryption uses an ephemeral X25519 key per message, HKDF-SHA256 and
ChaCha20-Poly1305 (ECIES style), so only the recipient can read the body. The
signature covers the ciphertext, the recipient and the timestamp, so a message
cannot be re-addressed, altered or replayed outside its time window.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from security.identity import DeviceIdentity, PublicIdentity, b64d, b64e, verify_signature

VERSION = 1
MAX_CLOCK_SKEW_SECONDS = 120
_INFO = b"jarvis-envelope-v1"


class EnvelopeError(ValueError):
    """Raised when an envelope fails authentication, decryption or freshness checks."""


def canonical(data: Dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _derive_key(shared: bytes, epk: bytes, recipient_xpub: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=epk + recipient_xpub, info=_INFO).derive(shared)


class ReplayGuard:
    """Remembers nonces for the freshness window; bounded so it cannot exhaust memory."""

    def __init__(self, window_seconds: int = 2 * MAX_CLOCK_SKEW_SECONDS, max_entries: int = 100_000):
        self.window = window_seconds
        self.max_entries = max_entries
        self._seen: "OrderedDict[str, float]" = OrderedDict()
        self._lock = threading.Lock()

    def check_and_store(self, sender: str, nonce: str, now: Optional[float] = None) -> bool:
        now = now or time.time()
        key = f"{sender}:{nonce}"
        with self._lock:
            while self._seen:
                oldest_key, ts = next(iter(self._seen.items()))
                if now - ts > self.window:
                    self._seen.pop(oldest_key)
                else:
                    break
            if key in self._seen:
                return False
            if len(self._seen) >= self.max_entries:
                # Never forget a nonce that is still fresh: that would re-open replay.
                # Under flood, refuse new messages until old nonces age out.
                return False
            self._seen[key] = now
            return True


def seal(
    identity: DeviceIdentity,
    msg_type: str,
    body: Dict[str, Any],
    recipient: Optional[PublicIdentity] = None,
    encrypt: bool = True,
) -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "v": VERSION,
        "type": msg_type,
        "from": identity.device_id,
        "to": recipient.device_id if recipient else None,
        "ts": time.time(),
        "nonce": os.urandom(16).hex(),
    }
    if encrypt and recipient is not None:
        eph = X25519PrivateKey.generate()
        epk = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        rx = b64d(recipient.exchange_key)
        key = _derive_key(eph.exchange(X25519PublicKey.from_public_bytes(rx)), epk, rx)
        nonce = os.urandom(12)
        aad = canonical({k: env[k] for k in ("v", "type", "from", "to", "ts", "nonce")})
        ct = ChaCha20Poly1305(key).encrypt(nonce, canonical(body), aad)
        env["enc"] = {"epk": b64e(epk), "n": b64e(nonce), "ct": b64e(ct)}
    else:
        env["body"] = body
    env["sig"] = identity.sign(canonical(env))
    return env


def open_envelope(
    env: Dict[str, Any],
    sender: PublicIdentity,
    me: Optional[DeviceIdentity],
    replay_guard: Optional[ReplayGuard],
    now: Optional[float] = None,
    max_skew: int = MAX_CLOCK_SKEW_SECONDS,
) -> Dict[str, Any]:
    """Verify and decrypt. Returns the body. Raises EnvelopeError on any failure.

    The caller looks up `sender` in its trust store first (by env["from"]);
    an unknown or revoked sender must be rejected before calling this.
    """
    if not isinstance(env, dict) or env.get("v") != VERSION:
        raise EnvelopeError("unsupported envelope version")
    if env.get("from") != sender.device_id:
        raise EnvelopeError("sender mismatch")
    if me is not None and env.get("to") not in (None, me.device_id):
        raise EnvelopeError("envelope addressed to another device")
    if "enc" in env and me is not None and env.get("to") != me.device_id:
        raise EnvelopeError("encrypted envelope must name its recipient")
    sig = env.get("sig")
    unsigned = {k: v for k, v in env.items() if k != "sig"}
    if not isinstance(sig, str) or not verify_signature(sender.signing_key, sig, canonical(unsigned)):
        raise EnvelopeError("bad signature")
    now = now or time.time()
    try:
        ts = float(env["ts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise EnvelopeError("missing timestamp") from exc
    if abs(now - ts) > max_skew:
        raise EnvelopeError("stale or future-dated envelope")
    if replay_guard is not None and not replay_guard.check_and_store(sender.device_id, str(env.get("nonce")), now):
        raise EnvelopeError("replayed envelope")

    if "enc" in env:
        if me is None:
            raise EnvelopeError("cannot decrypt without an identity")
        enc = env["enc"]
        try:
            epk = b64d(enc["epk"])
            rx = b64d(me.exchange_key)
            key = _derive_key(me._exchange.exchange(X25519PublicKey.from_public_bytes(epk)), epk, rx)
            aad = canonical({k: env[k] for k in ("v", "type", "from", "to", "ts", "nonce")})
            plain = ChaCha20Poly1305(key).decrypt(b64d(enc["n"]), b64d(enc["ct"]), aad)
        except Exception as exc:  # noqa: BLE001 - any failure is an auth failure
            raise EnvelopeError("decryption failed") from exc
        return json.loads(plain)
    body = env.get("body")
    if not isinstance(body, dict):
        raise EnvelopeError("missing body")
    return body
