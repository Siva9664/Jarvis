"""Client token exchange for the owner's dashboard / phone app."""

from fastapi import APIRouter, HTTPException, Request

from backend.app.core.auth import create_client_token, verify_cluster_secret
from backend.app.db.models import DBManager
from security.ratelimit import AttemptLimiter
from shared.protocols import ClientTokenRequest

router = APIRouter(prefix="/api/auth", tags=["auth"])
db = DBManager()

LOGIN_LOCKOUT_SECONDS = 300


def _locked_out(address: str, seconds: float) -> None:
    db.record_audit(actor=f"address:{address}", action="login_lockout", risk_level="CONFIRM", result="locked",
                    details=f"too many wrong cluster secrets, locked for {seconds:.0f} s")


# Per address, for everything that takes the cluster secret: client login and device registration.
logins = AttemptLimiter(LOGIN_LOCKOUT_SECONDS, on_lockout=_locked_out)


def check_login(secret: str, request: Request, actor: str, action: str) -> None:
    """Raises 429 while the address is locked out, 401 for a wrong secret."""
    address = request.client.host if request.client else "unknown"
    wait = logins.locked_for(address)
    if wait > 0:
        raise HTTPException(status_code=429, detail="Too many failed attempts. Try again later.",
                            headers={"Retry-After": str(int(wait) + 1)})
    if not verify_cluster_secret(secret):
        db.record_audit(actor=actor, action=action, risk_level="CONFIRM", result="denied",
                        details=f"wrong cluster secret, addr={address}")
        logins.failed(address)
        raise HTTPException(status_code=401, detail="Invalid cluster secret.")
    logins.succeeded(address)


@router.post("/client-token")
def issue_client_token(req: ClientTokenRequest, request: Request):
    check_login(req.cluster_secret, request, f"client:{req.client_name}", "client_token")
    db.record_audit(actor=f"client:{req.client_name}", action="client_token", risk_level="CONFIRM",
                    result="issued", details=f"addr={request.client.host if request.client else 'unknown'}")
    return {"token": create_client_token(req.client_name), "token_type": "bearer"}
