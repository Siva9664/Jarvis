"""Cryptographic device identity.

Each node owns two long-term key pairs:
- Ed25519 for signing (who sent this message),
- X25519, no longer used since links are TLS; kept so that existing identities stay valid.

The device id is derived from the Ed25519 public key, so it cannot be claimed
by a device that does not hold the private key.
"""

from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

_RAW = serialization.Encoding.Raw
_RAW_PUB = serialization.PublicFormat.Raw
_RAW_PRIV = serialization.PrivateFormat.Raw
_NOENC = serialization.NoEncryption()


def b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def device_id_for(signing_public_key_b64: str) -> str:
    """Stable device id: 'jv-' + first 20 hex chars of SHA-256(signing public key)."""
    return "jv-" + hashlib.sha256(b64d(signing_public_key_b64)).hexdigest()[:20]


def fingerprint(signing_public_key_b64: str) -> str:
    """Human-comparable fingerprint (groups of 4 hex chars) for pairing screens."""
    digest = hashlib.sha256(b64d(signing_public_key_b64)).hexdigest()[:24].upper()
    return " ".join(digest[i : i + 4] for i in range(0, len(digest), 4))


def verify_signature(signing_public_key_b64: str, signature_b64: str, data: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(b64d(signing_public_key_b64)).verify(b64d(signature_b64), data)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


@dataclass(frozen=True)
class PublicIdentity:
    """What a node shares with peers."""

    device_id: str
    name: str
    signing_key: str  # Ed25519 public key, base64url
    exchange_key: str  # X25519 public key, base64url

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "signing_key": self.signing_key,
            "exchange_key": self.exchange_key,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PublicIdentity":
        ident = cls(
            device_id=str(data["device_id"]),
            name=str(data.get("name") or data["device_id"]),
            signing_key=str(data["signing_key"]),
            exchange_key=str(data["exchange_key"]),
        )
        if device_id_for(ident.signing_key) != ident.device_id:
            raise ValueError("device_id does not match signing key")
        # Validate key encodings early.
        Ed25519PublicKey.from_public_bytes(b64d(ident.signing_key))
        if len(b64d(ident.exchange_key)) != 32:
            raise ValueError("invalid exchange key")
        return ident


class DeviceIdentity:
    """A node's private identity. Never serialise this over the network."""

    def __init__(self, signing: Ed25519PrivateKey, exchange: X25519PrivateKey, name: str):
        self._signing = signing
        self._exchange = exchange
        self.name = name
        self.signing_key = b64e(signing.public_key().public_bytes(_RAW, _RAW_PUB))
        self.exchange_key = b64e(exchange.public_key().public_bytes(_RAW, _RAW_PUB))
        self.device_id = device_id_for(self.signing_key)

    @classmethod
    def generate(cls, name: str = "jarvis-node") -> "DeviceIdentity":
        return cls(Ed25519PrivateKey.generate(), X25519PrivateKey.generate(), name)

    @classmethod
    def load_or_create(cls, key_dir: Path, name: str = "jarvis-node") -> "DeviceIdentity":
        """Load keys from `key_dir`, creating them (mode 0600, dir 0700) on first run."""
        key_dir = Path(key_dir)
        key_file = key_dir / "identity.key"
        if key_file.exists():
            raw = key_file.read_bytes()
            if len(raw) != 64:
                raise ValueError(f"Corrupt identity key file: {key_file}")
            return cls(
                Ed25519PrivateKey.from_private_bytes(raw[:32]),
                X25519PrivateKey.from_private_bytes(raw[32:]),
                name,
            )
        key_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(key_dir, 0o700)
        except OSError:
            pass
        ident = cls.generate(name)
        raw = ident._signing.private_bytes(_RAW, _RAW_PRIV, _NOENC) + ident._exchange.private_bytes(
            _RAW, _RAW_PRIV, _NOENC
        )
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        return ident

    @property
    def public(self) -> PublicIdentity:
        return PublicIdentity(self.device_id, self.name, self.signing_key, self.exchange_key)

    @property
    def signing_private(self) -> Ed25519PrivateKey:
        return self._signing

    @property
    def signing_public(self) -> Ed25519PublicKey:
        return self._signing.public_key()

    def sign(self, data: bytes) -> str:
        return b64e(self._signing.sign(data))

    def exchange(self, peer_exchange_key_b64: str) -> bytes:
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

        return self._exchange.exchange(X25519PublicKey.from_public_bytes(b64d(peer_exchange_key_b64)))
