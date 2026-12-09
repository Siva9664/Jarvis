"""
Interactive Approval Challenges REST API Router.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.owner_auth import require_owner
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from shared.protocols import ApprovalResolution

router = APIRouter(prefix="/api/approvals", tags=["approvals"], dependencies=[Depends(require_owner)])
db = DBManager()
conn_mgr = get_connection_manager()

@router.get("/pending", response_model=List[Dict[str, Any]])
def list_pending_approvals():
    return db.list_pending_approvals()

@router.post("/{approval_id}/resolve")
async def resolve_approval(approval_id: str, resolution: ApprovalResolution):
    success = db.resolve_approval(approval_id, resolution.approved)
    if not success:
        raise HTTPException(status_code=400, detail="Approval already resolved, expired, or not found.")

    # Broadcast resolution to agents and UI
    await conn_mgr.broadcast_to_clients({
        "type": "approval.resolved",
        "approval_id": approval_id,
        "approved": resolution.approved,
        "reason": resolution.reason,
    })

    # Forward resolution back to the agent holding the task
    appr = db.get_approval(approval_id)
    if appr and appr.get("device_id"):
        await conn_mgr.send_to_agent(appr["device_id"], {
            "type": "approval.resolved",
            "approval_id": approval_id,
            "approved": resolution.approved,
        })

    return {"success": True, "approval_id": approval_id, "approved": resolution.approved}
