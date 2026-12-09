"""
Single-owner authentication for the dashboard and operator API.

- One operator account (row id 1 in `users`), provisioned from the command line
  (`python -m backend.app.owner_cli set-password`). Only an scrypt hash is stored.
- Login creates a server-side session. The browser gets an opaque random value in
  an HttpOnly, SameSite=Strict cookie (Secure unless JARVIS_COOKIE_SECURE=0); the
  DB stores only its SHA-256. Logout and expiry invalidate the row, so a copied
  cookie stops working at once.
- CSRF: every state-changing request with a session cookie must send the
  session's CSRF token in `X-CSRF-Token` (the dashboard keeps it in memory only,
  never in browser storage) and, if the browser sends an Origin, it must be an
  allowed origin.
- Failed logins are rate limited per client address and globally.
- Device (agent) JWTs are never accepted here: operator access needs the cookie.
"""

import base64
import hashlib
import hmac
import logging
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from fastapi import HTTPException, Request

from backend.app.core.config import get_config
from backend.app.db.database import get_db

logger = logging.getLogger(__name__)

SESSION_COOKIE = "jarvis_session"
CSRF_HEADER = "X-CSRF-Token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
OWNER_ID = 1

# scrypt: n=2**15, r=8, p=1 needs 32 MiB; maxmem leaves headroom.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**15, 8, 1
_SCRYPT_MAXMEM = 64 * 1024 * 1024
MIN_PASSWORD_LENGTH = 12

# Clock indirection so tests can move time forward.
_now = time.time


# --- Password hashing -------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, maxmem=_SCRYPT_MAXMEM, dklen=32
    )
    b64 = base64.b64encode
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${b64(salt).decode()}${b64(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        digest = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt_b64), n=int(n), r=int(r), p=int(p),
            maxmem=_SCRYPT_MAXMEM, dklen=len(expected),
        )
        return hmac.compare_digest(digest, expected)
    except Exception:
        return False


# Used when no owner exists, so a failed login costs the same time either way.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


# --- Owner account -----------------------------------------------------------

def set_owner_password(username: str, password: str) -> None:
    """Create or replace the single owner account and revoke all its sessions."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    if not username.strip():
        raise ValueError("username must not be empty")
    pw_hash = hash_password(password)
    with get_db().get_connection() as conn:
        conn.execute("DELETE FROM users WHERE id != ?", (OWNER_ID,))
        conn.execute(
            """
            INSERT INTO users (id, username, email, password_hash, is_admin) VALUES (?, ?, '', ?, 1)
            ON CONFLICT(id) DO UPDATE SET username = excluded.username, password_hash = excluded.password_hash
            """,
            (OWNER_ID, username.strip(), pw_hash),
        )
        conn.execute("UPDATE owner_sessions SET revoked_at = ? WHERE revoked_at IS NULL", (_now(),))
        conn.commit()


def get_owner() -> Optional[Dict[str, str]]:
    with get_db().get_connection() as conn:
        row = conn.execute("SELECT username, password_hash FROM users WHERE id = ?", (OWNER_ID,)).fetchone()
        return dict(row) if row else None


def check_credentials(username: str, password: str) -> bool:
    owner = get_owner()
    if not owner:
        verify_password(password, _DUMMY_HASH)
        return False
    name_ok = hmac.compare_digest(username.encode(), owner["username"].encode())
    pw_ok = verify_password(password, owner["password_hash"])
    return name_ok and pw_ok


# --- Sessions ----------------------------------------------------------------

@dataclass
class OwnerSession:
    token_hash: str
    csrf_token: str
    expires_at: float


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session() -> tuple[str, OwnerSession]:
    """Returns (cookie value, session). Only the hash of the cookie value is stored."""
    token = secrets.token_urlsafe(32)
    session = OwnerSession(
        token_hash=_hash_token(token),
        csrf_token=secrets.token_urlsafe(32),
        expires_at=_now() + get_config().session_ttl_hours * 3600,
    )
    with get_db().get_connection() as conn:
        conn.execute(
            "INSERT INTO owner_sessions (token_hash, csrf_token, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (session.token_hash, session.csrf_token, _now(), session.expires_at),
        )
        conn.commit()
    return token, session


def get_session_by_hash(token_hash: str) -> Optional[OwnerSession]:
    with get_db().get_connection() as conn:
        row = conn.execute(
            "SELECT token_hash, csrf_token, expires_at FROM owner_sessions "
            "WHERE token_hash = ? AND revoked_at IS NULL AND expires_at > ?",
            (token_hash, _now()),
        ).fetchone()
    return OwnerSession(**dict(row)) if row else None


def lookup_session(token: Optional[str]) -> Optional[OwnerSession]:
    if not token:
        return None
    return get_session_by_hash(_hash_token(token))


def revoke_session(token_hash: str) -> None:
    with get_db().get_connection() as conn:
        conn.execute("UPDATE owner_sessions SET revoked_at = ? WHERE token_hash = ?", (_now(), token_hash))
        conn.commit()


def revoke_all_sessions() -> None:
    with get_db().get_connection() as conn:
        conn.execute("UPDATE owner_sessions SET revoked_at = ? WHERE revoked_at IS NULL", (_now(),))
        conn.commit()


def session_is_valid(token_hash: str) -> bool:
    return get_session_by_hash(token_hash) is not None


def set_session_cookie(response, token: str, session: OwnerSession) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=max(0, int(session.expires_at - _now())),
        httponly=True,
        secure=get_config().cookie_secure,
        samesite="strict",
        path="/",
    )


def clear_session_cookie(response) -> None:
    response.delete_cookie(
        SESSION_COOKIE, path="/", httponly=True, secure=get_config().cookie_secure, samesite="strict"
    )


# --- Origin / CSRF -----------------------------------------------------------

def origin_allowed(origin: Optional[str]) -> bool:
    return bool(origin) and origin.rstrip("/") in get_config().allowed_origins


def check_request_origin(request: Request) -> None:
    """Reject cross-site state changes. Browsers send Origin on POST; non-browser clients may omit it."""
    origin = request.headers.get("origin")
    if origin is not None and not origin_allowed(origin):
        raise HTTPException(status_code=403, detail="Origin not allowed.")


# --- Login rate limiting -----------------------------------------------------

class LoginRateLimiter:
    """Sliding window of failed logins: per client address and across all clients."""

    def __init__(self, per_client: int = 5, global_limit: int = 30, window_seconds: float = 900):
        self.per_client = per_client
        self.global_limit = global_limit
        self.window = window_seconds
        self._by_client: Dict[str, Deque[float]] = {}
        self._all: Deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, q: Deque[float], now: float) -> None:
        while q and q[0] <= now - self.window:
            q.popleft()

    def retry_after(self, client: str) -> Optional[int]:
        """Seconds to wait if this client is currently blocked, else None."""
        now = _now()
        with self._lock:
            q = self._by_client.get(client, deque())
            self._prune(q, now)
            self._prune(self._all, now)
            if len(q) >= self.per_client:
                return int(q[0] + self.window - now) + 1
            if len(self._all) >= self.global_limit:
                return int(self._all[0] + self.window - now) + 1
        return None

    def record_failure(self, client: str) -> None:
        now = _now()
        with self._lock:
            self._by_client.setdefault(client, deque()).append(now)
            self._all.append(now)

    def reset(self, client: Optional[str] = None) -> None:
        with self._lock:
            if client is None:
                self._by_client.clear()
                self._all.clear()
            else:
                self._by_client.pop(client, None)


login_limiter = LoginRateLimiter()


# --- FastAPI dependency ------------------------------------------------------

def require_owner(request: Request) -> OwnerSession:
    """Operator access: a valid owner session cookie, plus CSRF on state changes.

    Bearer tokens (device JWTs) are deliberately ignored: a device credential
    never grants operator privileges.
    """
    session = lookup_session(request.cookies.get(SESSION_COOKIE))
    if session is None:
        raise HTTPException(status_code=401, detail="Sign in required.")
    if request.method not in SAFE_METHODS:
        check_request_origin(request)
        sent = request.headers.get(CSRF_HEADER, "")
        if not sent or not hmac.compare_digest(sent.encode(), session.csrf_token.encode()):
            raise HTTPException(status_code=403, detail="Missing or invalid CSRF token.")
    return session
