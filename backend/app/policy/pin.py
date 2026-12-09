"""PIN check for CONFIRM_PIN actions.

A CONFIRM_PIN approval must pass `verify_pin()` in addition to the owner's tap.
The real verifier (hashed PIN in the hub DB, rate limiting, lockout, or a phone
biometric attestation) is not built yet. Until then `StubPinVerifier` is used:

- If `JARVIS_DEV_PIN` is set in the environment it is compared in constant time.
  This exists for tests and local development only; deployments must not set it.
- Otherwise every PIN is rejected (fail closed), so CONFIRM_PIN actions cannot pass.

There is no default PIN anywhere in code. Install a real verifier with
`set_pin_verifier()`.
"""

import hmac
import os
from typing import Protocol

DEV_PIN_ENV = "JARVIS_DEV_PIN"


class PinVerifier(Protocol):
    def verify(self, user_id: str, pin: str) -> bool:
        """Return True only if `pin` is the correct PIN for `user_id`."""
        ...


class StubPinVerifier:
    """Dev/test stub: accepts only `JARVIS_DEV_PIN` when set, else rejects every PIN."""

    def verify(self, user_id: str, pin: str) -> bool:
        expected = os.getenv(DEV_PIN_ENV)
        if not expected:
            return False
        return hmac.compare_digest(pin.encode(), expected.encode())


_verifier: PinVerifier = StubPinVerifier()


def get_pin_verifier() -> PinVerifier:
    return _verifier


def set_pin_verifier(verifier: PinVerifier) -> None:
    global _verifier
    _verifier = verifier


def verify_pin(user_id: str, pin: str) -> bool:
    if not pin:
        return False
    return _verifier.verify(user_id, pin)
