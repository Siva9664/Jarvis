"""Client token exchange for the owner's dashboard / phone app."""

import threading
import time
from collections import defaultdict
from typing import Dict, List

from fastapi import APIRouter, HTTPException, Request

from backend.app.core.auth import create_client_token, verify_cluster_secret
from backend.app.db.models import DBManager
from shared.protocols import ClientTokenRequest

router = APIRouter(prefix="/api/auth", tags=["auth"])
db = DBManager()

# Simple per-address throttle so the cluster secret cannot be brute-forced.
_MAX_FAILURES = 5
_WINDOW_SECONDS = 300
_failures: Dict[str, List[float]] = defaultdict(list)
_lock = threading.Lock()


def _throttled(addr: str) -> bool:
    now = time.time()
    with _lock:
        recent = [t for t in _failures[addr] if now - t < _WINDOW_SECONDS]
        _failures[addr] = recent
        return len(recent) >= _MAX_FAILURES


@router.post("/client-token")
def issue_client_token(req: ClientTokenRequest, request: Request):
    addr = request.client.host if request.client else "unknown"
    if _throttled(addr):
        raise HTTPException(status_code=429, detail="Too many failed attempts. Try again later.")
    if not verify_cluster_secret(req.cluster_secret):
        with _lock:
            _failures[addr].append(time.time())
        db.record_audit(actor=f"client:{req.client_name}", action="client_token", risk_level="CONFIRM",
                        result="denied", details=f"addr={addr}")
        raise HTTPException(status_code=401, detail="Invalid cluster secret.")
    db.record_audit(actor=f"client:{req.client_name}", action="client_token", risk_level="CONFIRM",
                    result="issued", details=f"addr={addr}")
    return {"token": create_client_token(req.client_name), "token_type": "bearer"}
