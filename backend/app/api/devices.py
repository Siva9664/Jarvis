"""
Device management REST API endpoints.

Registration needs the cluster secret and, once a device id is bound to a
public key, a signature from that key (trust on first use). Revoked devices
cannot register or reconnect.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.app.api.auth import check_login
from backend.app.core.auth import (
    create_device_token,
    require_client,
    verify_registration_signature,
)
from backend.app.core.identity import hub_identity
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from shared.protocols import DeviceRegistrationRequest, DeviceRegistrationResponse

router = APIRouter(prefix="/api/devices", tags=["devices"])
db = DBManager()
conn_mgr = get_connection_manager()

REVOKED = "revoked"


@router.post("/register", response_model=DeviceRegistrationResponse)
def register_device(req: DeviceRegistrationRequest, request: Request):
    check_login(req.cluster_secret, request, f"agent:{req.device_id}", "device_register")

    existing = db.get_device(req.device_id)
    if existing and existing.get("status") == REVOKED:
        raise HTTPException(status_code=403, detail="Device has been revoked.")
    error = verify_registration_signature(
        req.device_id, req.public_key, req.signature, req.signed_at,
        existing.get("public_key") if existing else None,
    )
    if error:
        db.record_audit(actor=f"agent:{req.device_id}", action="device_register", risk_level="CONFIRM",
                        result="denied", device_id=req.device_id, details=error)
        raise HTTPException(status_code=401, detail=error)

    db.register_or_update_device(req)
    token = create_device_token(req.device_id, role="agent")
    return DeviceRegistrationResponse(
        success=True,
        device_id=req.device_id,
        auth_token=token,
        message=f"Device '{req.name}' successfully registered.",
        hub=hub_identity().public.to_dict(),
    )


@router.get("", response_model=List[Dict[str, Any]], dependencies=[Depends(require_client)])
def list_devices():
    devices = db.list_devices()
    for d in devices:
        d["ws_connected"] = conn_mgr.is_agent_connected(d["device_id"])
    return devices


@router.get("/{device_id}", response_model=Dict[str, Any], dependencies=[Depends(require_client)])
def get_device(device_id: str):
    dev = db.get_device(device_id)
    if not dev:
        raise HTTPException(status_code=404, detail="Device not found.")
    dev["ws_connected"] = conn_mgr.is_agent_connected(device_id)
    return dev


@router.post("/{device_id}/revoke")
async def revoke_device(device_id: str, client: Dict[str, Any] = Depends(require_client)):
    if not db.get_device(device_id):
        raise HTTPException(status_code=404, detail="Device not found.")
    db.set_device_status(device_id, REVOKED)
    await conn_mgr.disconnect_agent(device_id, reason="revoked")
    db.record_audit(actor=client.get("sub", "client"), action="device_revoke", risk_level="CONFIRM",
                    result="revoked", device_id=device_id)
    await conn_mgr.broadcast_to_clients({"type": "device.status_changed", "device_id": device_id, "status": REVOKED})
    return {"success": True, "device_id": device_id, "status": REVOKED}
