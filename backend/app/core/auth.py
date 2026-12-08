"""
Authentication and Token Management for Central Brain.
"""

import hmac
import time
from typing import Any, Dict, Optional

import jwt

from backend.app.core.config import get_config

ALGORITHM = "HS256"

def verify_cluster_secret(secret: str) -> bool:
    """Validates cluster secret during device onboarding."""
    return hmac.compare_digest(secret.encode(), get_config().cluster_secret.encode())

def create_device_token(device_id: str, role: str = "agent") -> str:
    """Generates a signed JWT access token for a device or client."""
    config = get_config()
    now = time.time()
    payload = {
        "sub": device_id,
        "role": role,
        "iat": now,
        "exp": now + (config.token_expiry_hours * 3600),
    }
    return jwt.encode(payload, config.jwt_secret, algorithm=ALGORITHM)

def decode_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes and validates a JWT token."""
    config = get_config()
    try:
        payload = jwt.decode(token, config.jwt_secret, algorithms=[ALGORITHM])
        return payload
    except (jwt.PyJWTError, Exception):
        return None
