"""PIN check for CONFIRM_PIN approvals.

A CONFIRM_PIN approval must pass `verify_pin()` in addition to the owner's tap.
The default verifier checks `JARVIS_OWNER_PIN_HASH` (Argon2id, see
`security.pin`) with rate limiting and lockout. With no hash configured, every
PIN is rejected (fail closed).
"""

from typing import Optional, Protocol

from security.pin import HashedPinVerifier


class PinVerifier(Protocol):
    def verify(self, user_id: str, pin: str) -> bool:
        """Return True only if `pin` is the correct PIN for `user_id`."""
        ...


class StubPinVerifier:
    """Rejects every PIN (fail closed)."""

    def verify(self, user_id: str, pin: str) -> bool:
        return False


_verifier: Optional[PinVerifier] = None


def _locked_out(user_id: str, seconds: float) -> None:
    from backend.app.db.models import DBManager

    DBManager().record_audit(actor=user_id, action="pin_lockout", risk_level="CONFIRM_PIN", result="locked",
                             details=f"too many wrong PINs, locked for {seconds:.0f} s")


def get_pin_verifier() -> PinVerifier:
    global _verifier
    if _verifier is None:
        from backend.app.core.config import get_config

        _verifier = HashedPinVerifier(get_config().owner_pin_hash, on_lockout=_locked_out)
    return _verifier


def set_pin_verifier(verifier: Optional[PinVerifier]) -> None:
    """Install a verifier; None re-reads the configured hash on next use."""
    global _verifier
    if isinstance(verifier, HashedPinVerifier) and verifier.limiter.on_lockout is None:
        verifier.limiter.on_lockout = _locked_out
    _verifier = verifier


def verify_pin(pin: str) -> bool:
    """Counted for the hub as a whole. A client chooses its own name, so counting per client would not limit it."""
    if not pin:
        return False
    return get_pin_verifier().verify("owner", pin)
