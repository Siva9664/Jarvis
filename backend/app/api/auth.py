"""
Owner login, session lookup and logout.

Credentials travel only in the JSON body of POST /auth/login; the session lives
in an HttpOnly cookie; the CSRF token is returned in JSON for the dashboard to
keep in memory.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from backend.app.core import owner_auth
from backend.app.core.owner_auth import (
    SESSION_COOKIE,
    OwnerSession,
    check_request_origin,
    require_owner,
)
from backend.app.router.registry import get_connection_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])
conn_mgr = get_connection_manager()


class LoginRequest(BaseModel):
    username: str = Field(..., max_length=128)
    password: str = Field(..., max_length=1024)


def _session_body(session: OwnerSession) -> dict:
    owner = owner_auth.get_owner() or {}
    return {
        "username": owner.get("username"),
        "csrf_token": session.csrf_token,
        "expires_at": session.expires_at,
    }


@router.post("/login")
def login(req: LoginRequest, request: Request, response: Response):
    check_request_origin(request)
    client = request.client.host if request.client else "unknown"
    wait = owner_auth.login_limiter.retry_after(client)
    if wait is not None:
        raise HTTPException(status_code=429, detail="Too many failed sign-in attempts.", headers={"Retry-After": str(wait)})

    if not owner_auth.check_credentials(req.username, req.password):
        owner_auth.login_limiter.record_failure(client)
        logger.warning("Failed owner sign-in from %s", client)  # never log the submitted values
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    owner_auth.login_limiter.reset(client)
    # A pre-existing cookie (e.g. fixation attempt) is replaced, never reused.
    old = owner_auth.lookup_session(request.cookies.get(SESSION_COOKIE))
    if old:
        owner_auth.revoke_session(old.token_hash)
    token, session = owner_auth.create_session()
    owner_auth.set_session_cookie(response, token, session)
    response.headers["Cache-Control"] = "no-store"
    return _session_body(session)


@router.get("/session")
def current_session(response: Response, session: OwnerSession = Depends(require_owner)):
    response.headers["Cache-Control"] = "no-store"
    return _session_body(session)


@router.post("/logout")
async def logout(response: Response, session: OwnerSession = Depends(require_owner)):
    owner_auth.revoke_session(session.token_hash)
    owner_auth.clear_session_cookie(response)
    await conn_mgr.close_clients_for_session(session.token_hash)
    return {"success": True}
