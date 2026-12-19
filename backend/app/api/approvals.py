"""
Interactive approval challenges REST API.

Approvals are bound to the exact operation (operation_hash) by the policy
engine. CONFIRM_PIN approvals additionally require the owner's PIN, checked by
a rate-limited scrypt verifier. Expired approvals cannot be resolved.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.auth import require_client
from backend.app.db.models import DBManager
from backend.app.policy.pin import verify_pin
from backend.app.router.registry import get_connection_manager
from shared.constants import RiskLevel
from shared.protocols import ApprovalResolution

router = APIRouter(prefix="/api/approvals", tags=["approvals"], dependencies=[Depends(require_client)])
db = DBManager()
conn_mgr = get_connection_manager()


@router.get("/pending", response_model=List[Dict[str, Any]])
def list_pending_approvals():
    return db.list_pending_approvals()


@router.post("/{approval_id}/resolve")
async def resolve_approval(
    approval_id: str,
    resolution: ApprovalResolution,
    client: Dict[str, Any] = Depends(require_client),
):
    appr = db.get_approval(approval_id)
    if not appr:
        raise HTTPException(status_code=404, detail="Approval not found.")

    actor = client.get("sub", "client")
    if resolution.approved and appr.get("risk_level") == RiskLevel.CONFIRM_PIN.value:
        if not verify_pin(actor, resolution.pin or ""):
            db.record_audit(actor=actor, action="approval_resolve", risk_level=RiskLevel.CONFIRM_PIN.value,
                            result="pin_rejected", device_id=appr.get("device_id"),
                            details=f"approval_id={approval_id}")
            raise HTTPException(status_code=403, detail="PIN required or incorrect (or temporarily locked).")

    if not db.resolve_approval(approval_id, resolution.approved):
        raise HTTPException(status_code=400, detail="Approval already resolved, expired, or not found.")

    db.record_audit(actor=actor, action="approval_resolve", risk_level=appr.get("risk_level") or "UNKNOWN",
                    result="approved" if resolution.approved else "rejected", device_id=appr.get("device_id"),
                    details=f"approval_id={approval_id} hash={appr.get('operation_hash')}")

    message = {
        "type": "approval.resolved",
        "approval_id": approval_id,
        "approved": resolution.approved,
        "reason": resolution.reason,
        "operation_hash": appr.get("operation_hash"),
        "action_hash": appr.get("operation_hash"),  # the device checks that this is the action it asked about
        "pin_verified": resolution.approved and appr.get("risk_level") == RiskLevel.CONFIRM_PIN.value,
    }
    await conn_mgr.broadcast_to_clients(message)
    if appr.get("device_id"):
        await conn_mgr.send_to_agent(appr["device_id"], message)

    return {"success": True, "approval_id": approval_id, "approved": resolution.approved}
