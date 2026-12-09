"""PIN check for CONFIRM_PIN actions — interface only.

A CONFIRM_PIN approval must pass `verify_pin()` in addition to the user's tap.
The real verifier (hashed PIN in the hub DB, rate limiting, lockout) is not
built yet; until then the stub fails closed, so CONFIRM_PIN actions cannot be
approved. Install a real verifier with `set_pin_verifier()`.
"""

from typing import Protocol


class PinVerifier(Protocol):
    def verify(self, user_id: str, pin: str) -> bool:
        """Return True only if `pin` is the correct PIN for `user_id`."""
        ...


class StubPinVerifier:
    """Placeholder: rejects every PIN (fail closed)."""

    def verify(self, user_id: str, pin: str) -> bool:
        return False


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
