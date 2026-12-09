"""
Device management REST API endpoints.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.auth import create_device_token, verify_cluster_secret
from backend.app.core.owner_auth import require_owner
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from shared.protocols import DeviceRegistrationRequest, DeviceRegistrationResponse

# Agents register with the cluster secret (no owner session); everything else is operator-only.
registration_router = APIRouter(prefix="/api/devices", tags=["devices"])
router = APIRouter(prefix="/api/devices", tags=["devices"], dependencies=[Depends(require_owner)])
db = DBManager()
conn_mgr = get_connection_manager()

@registration_router.post("/register", response_model=DeviceRegistrationResponse)
def register_device(req: DeviceRegistrationRequest):
    if not verify_cluster_secret(req.cluster_secret):
        raise HTTPException(status_code=401, detail="Invalid cluster secret.")

    db.register_or_update_device(req)
    token = create_device_token(req.device_id, role="agent")
    return DeviceRegistrationResponse(
        success=True,
        device_id=req.device_id,
        auth_token=token,
        message=f"Device '{req.name}' successfully registered.",
    )

@router.get("", response_model=List[Dict[str, Any]])
def list_devices():
    devices = db.list_devices()
    for d in devices:
        d["ws_connected"] = conn_mgr.is_agent_connected(d["device_id"])
    return devices

@router.get("/{device_id}", response_model=Dict[str, Any])
def get_device(device_id: str):
    dev = db.get_device(device_id)
    if not dev:
        raise HTTPException(status_code=404, detail="Device not found.")
    dev["ws_connected"] = conn_mgr.is_agent_connected(device_id)
    return dev
