"""
Interactive Approval Challenges REST API Router.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from backend.app.db.models import DBManager
from backend.app.policy.pin import verify_pin
from backend.app.router.registry import get_connection_manager
from shared.constants import RiskLevel
from shared.protocols import ApprovalResolution

router = APIRouter(prefix="/api/approvals", tags=["approvals"])
db = DBManager()
conn_mgr = get_connection_manager()

@router.get("/pending", response_model=List[Dict[str, Any]])
def list_pending_approvals():
    return db.list_pending_approvals()

@router.post("/{approval_id}/resolve")
async def resolve_approval(approval_id: str, resolution: ApprovalResolution):
    appr = db.get_approval(approval_id)
    if not appr:
        raise HTTPException(status_code=400, detail="Approval already resolved, expired, or not found.")

    # CONFIRM_PIN: approving needs the owner's PIN as well as the tap. Rejecting never does.
    if resolution.approved and appr.get("risk_level") == RiskLevel.CONFIRM_PIN.value:
        if not verify_pin("owner", resolution.pin or ""):
            db.record_audit(
                actor="owner",
                action="approval_resolve",
                risk_level=RiskLevel.CONFIRM_PIN.value,
                result="pin_rejected",
                device_id=appr.get("device_id"),
                details=approval_id,
            )
            raise HTTPException(status_code=403, detail="This action needs a valid PIN.")

    success = db.resolve_approval(approval_id, resolution.approved)
    if not success:
        raise HTTPException(status_code=400, detail="Approval already resolved, expired, or not found.")
    db.record_audit(
        actor="owner",
        action="approval_resolve",
        risk_level=appr.get("risk_level") or "UNKNOWN",
        result="approved" if resolution.approved else "rejected",
        device_id=appr.get("device_id"),
        details=approval_id,
    )

    # Broadcast resolution to agents and UI
    await conn_mgr.broadcast_to_clients({
        "type": "approval.resolved",
        "approval_id": approval_id,
        "approved": resolution.approved,
        "reason": resolution.reason,
    })

    # Forward resolution back to the agent holding the task
    if appr.get("device_id"):
        await conn_mgr.send_to_agent(appr["device_id"], {
            "type": "approval.resolved",
            "approval_id": approval_id,
            "approved": resolution.approved,
        })

    return {"success": True, "approval_id": approval_id, "approved": resolution.approved}
