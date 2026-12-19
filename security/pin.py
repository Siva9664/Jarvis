"""The owner's PIN: stored only as an Argon2id hash, checked with rate limiting and lockout.

    python -m security.pin            # asks for the PIN, prints the hash

Put the hash into ``JARVIS_OWNER_PIN_HASH`` (env / /etc/jarvis/jarvis.env), in single quotes because it contains ``$``.
A device can also be given its PIN on the node page. Anything that is not an Argon2id hash is refused at start, so that
neither a PIN in plain text nor the scrypt hashes of earlier versions can be in use.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from argon2 import PasswordHasher, Type, extract_parameters, profiles
from argon2.exceptions import Argon2Error, InvalidHashError

from security.ratelimit import AttemptLimiter

BASE_LOCKOUT_SECONDS = 60
_HASHER = PasswordHasher.from_parameters(profiles.RFC_9106_LOW_MEMORY)


class PinHashError(ValueError):
    """What is stored as the PIN is not an Argon2id hash."""


def hash_pin(pin: str) -> str:
    if not pin or len(pin) < 4:
        raise ValueError("PIN must be at least 4 characters")
    return _HASHER.hash(pin)


def require_pin_hash(encoded: Optional[str], where: str) -> Optional[str]:
    """The stored hash, if it is one. Never repeats the value: it could be the PIN itself."""
    if not encoded:
        return None
    try:
        if extract_parameters(encoded).type is Type.ID:
            return encoded
    except InvalidHashError:
        pass
    raise PinHashError(f"{where} does not hold an Argon2id hash. Make one with: python -m security.pin")


def check_pin_hash(pin: str, encoded: str) -> bool:
    try:
        require_pin_hash(encoded, "the PIN hash")
        return _HASHER.verify(encoded, pin)
    except (Argon2Error, InvalidHashError, PinHashError):
        return False


class HashedPinVerifier:
    """Checks a PIN against a stored hash. After 5 wrong ones the name is locked: 60 s, 120 s, 240 s, ..."""

    def __init__(self, pin_hash: Optional[str], clock=time.monotonic,
                 on_lockout: Optional[Callable[[str, float], None]] = None):
        self.pin_hash = require_pin_hash(pin_hash, "the configured PIN")
        self.limiter = AttemptLimiter(BASE_LOCKOUT_SECONDS, clock=clock, on_lockout=on_lockout)
        self._one_at_a_time = threading.Lock()  # or many guesses at once would all start before the first is counted

    def locked_for(self, user_id: str) -> float:
        return self.limiter.locked_for(user_id)

    def verify(self, user_id: str, pin: str) -> bool:
        if not self.pin_hash or not pin:
            return False
        with self._one_at_a_time:
            if self.locked_for(user_id) > 0:
                return False
            if check_pin_hash(pin, self.pin_hash):
                self.limiter.succeeded(user_id)
                return True
            self.limiter.failed(user_id)
            return False


if __name__ == "__main__":  # pragma: no cover - interactive helper
    import getpass

    first = getpass.getpass("New owner PIN: ")
    if first != getpass.getpass("Repeat PIN: "):
        raise SystemExit("PINs do not match")
    print(hash_pin(first))
