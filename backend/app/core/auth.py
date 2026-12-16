"""
Authentication and token management for the optional JARVIS hub.

Roles:
- "agent": a device agent (token from /api/devices/register).
- "client": the owner's dashboard / phone app (token from /api/auth/client-token).

Every REST endpoint except /health, device registration and client-token
exchange requires a client token. Agent tokens cannot call client endpoints.
"""

import hmac
import time
import uuid
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.core.config import get_config
from security.identity import verify_signature

ALGORITHM = "HS256"
REGISTRATION_MAX_SKEW_SECONDS = 120

_bearer = HTTPBearer(auto_error=False)


def verify_cluster_secret(secret: str) -> bool:
    """Validates cluster secret during device onboarding."""
    return hmac.compare_digest((secret or "").encode(), get_config().cluster_secret.encode())


def _issue(sub: str, role: str, hours: float, extra: Optional[Dict[str, Any]] = None) -> str:
    config = get_config()
    now = time.time()
    payload = {"sub": sub, "role": role, "iat": now, "exp": now + hours * 3600, "jti": uuid.uuid4().hex}
    payload.update(extra or {})
    return jwt.encode(payload, config.jwt_secret, algorithm=ALGORITHM)


def create_device_token(device_id: str, role: str = "agent") -> str:
    """Generates a signed JWT access token for a device."""
    return _issue(device_id, role, get_config().token_expiry_hours)


def create_client_token(client_name: str) -> str:
    return _issue(f"client:{client_name}", "client", get_config().client_token_expiry_hours)


def decode_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes and validates a JWT token. Returns None if invalid or expired."""
    if not token:
        return None
    try:
        return jwt.decode(token, get_config().jwt_secret, algorithms=[ALGORITHM], options={"require": ["exp", "sub"]})
    except Exception:
        return None


def require_client(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> Dict[str, Any]:
    """FastAPI dependency: a valid, unexpired owner-client token."""
    payload = decode_token(creds.credentials) if creds else None
    if not payload or payload.get("role") != "client":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid client token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def registration_message(device_id: str, signed_at: float) -> bytes:
    return f"jarvis-register|{device_id}|{signed_at:.3f}".encode()


def verify_registration_signature(
    device_id: str,
    public_key: Optional[str],
    signature: Optional[str],
    signed_at: Optional[float],
    stored_public_key: Optional[str],
) -> Optional[str]:
    """Check a device's proof of key possession. Returns an error string, or None if OK.

    Trust on first use: once a device id is bound to a public key, every later
    registration for that id must be signed by the same key. (Legacy device ids
    such as "pc-linux" are allowed; the binding is what stops a takeover.)
    """
    if stored_public_key and public_key != stored_public_key:
        return "Device id is bound to a different key."
    if public_key is None:
        return None if not stored_public_key else "This device must sign its registration."
    if signature is None or signed_at is None:
        return "Missing registration signature."
    if abs(time.time() - float(signed_at)) > REGISTRATION_MAX_SKEW_SECONDS:
        return "Registration signature is stale."
    if not verify_signature(public_key, signature, registration_message(device_id, float(signed_at))):
        return "Bad registration signature."
    return None
