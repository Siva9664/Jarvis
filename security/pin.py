"""Owner PIN hashing and verification with rate limiting and lockout.

Hash format: ``scrypt$<n>$<r>$<p>$<salt b64>$<hash b64>``. Generate one with

    python -m security.pin            # prompts for the PIN, prints the hash

and put it in ``JARVIS_OWNER_PIN_HASH`` (env / /etc/jarvis/jarvis.env).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from typing import Dict, Optional, Tuple

from security.identity import b64d, b64e

_N, _R, _P = 2**14, 8, 1
MAX_FAILURES = 5
BASE_LOCKOUT_SECONDS = 60


def hash_pin(pin: str, salt: Optional[bytes] = None) -> str:
    if not pin or len(pin) < 4:
        raise ValueError("PIN must be at least 4 characters")
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(pin.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${b64e(salt)}${b64e(digest)}"


def check_pin_hash(pin: str, encoded: str) -> bool:
    try:
        algo, n, r, p, salt, digest = encoded.split("$")
        if algo != "scrypt":
            return False
        calc = hashlib.scrypt(pin.encode(), salt=b64d(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(calc, b64d(digest))
    except Exception:  # noqa: BLE001 - malformed hash never verifies
        return False


class HashedPinVerifier:
    """Checks a PIN against a stored scrypt hash, locking out after repeated failures.

    Lockout doubles each time it triggers (60 s, 120 s, 240 s, ...) and resets
    after a correct PIN.
    """

    def __init__(self, pin_hash: Optional[str], clock=time.monotonic):
        self.pin_hash = pin_hash
        self._clock = clock
        self._state: Dict[str, Tuple[int, float, int]] = {}  # user -> (failures, locked_until, lockouts)
        self._lock = threading.Lock()

    def locked_for(self, user_id: str) -> float:
        with self._lock:
            _, until, _ = self._state.get(user_id, (0, 0.0, 0))
            return max(0.0, until - self._clock())

    def verify(self, user_id: str, pin: str) -> bool:
        if not self.pin_hash or not pin:
            return False
        if self.locked_for(user_id) > 0:
            return False
        ok = check_pin_hash(pin, self.pin_hash)
        with self._lock:
            failures, until, lockouts = self._state.get(user_id, (0, 0.0, 0))
            if ok:
                self._state.pop(user_id, None)
                return True
            failures += 1
            if failures >= MAX_FAILURES:
                lockouts += 1
                until = self._clock() + BASE_LOCKOUT_SECONDS * (2 ** (lockouts - 1))
                failures = 0
            self._state[user_id] = (failures, until, lockouts)
            return False


if __name__ == "__main__":  # pragma: no cover - interactive helper
    import getpass

    first = getpass.getpass("New owner PIN: ")
    if first != getpass.getpass("Repeat PIN: "):
        raise SystemExit("PINs do not match")
    print(hash_pin(first))
