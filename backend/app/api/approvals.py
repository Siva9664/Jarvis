"""
Interactive Approval Challenges REST API Router.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.owner_auth import require_owner
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from shared.constants import TaskStatus
from shared.protocols import ApprovalResolution

STOPPED_OR_STOPPING = {s.value for s in (TaskStatus.CANCELLING, TaskStatus.CANCEL_UNCONFIRMED, TaskStatus.CANCELLED)}

router = APIRouter(prefix="/api/approvals", tags=["approvals"], dependencies=[Depends(require_owner)])
db = DBManager()
conn_mgr = get_connection_manager()

@router.get("/pending", response_model=List[Dict[str, Any]])
def list_pending_approvals():
    return db.list_pending_approvals()

@router.post("/{approval_id}/resolve")
async def resolve_approval(approval_id: str, resolution: ApprovalResolution):
    appr = db.get_approval(approval_id)
    task = db.get_task(appr["task_id"]) if appr else None
    if resolution.approved and task and task["status"] in STOPPED_OR_STOPPING:
        # Normally already REJECTED by the stop; this also covers a decision racing the stop.
        db.resolve_approval(approval_id, False)
        raise HTTPException(status_code=409, detail="The task was stopped; it cannot be approved.")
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

    if resolution.approved and appr:
        db.transition_task(appr["task_id"], TaskStatus.EXECUTING, (TaskStatus.WAITING_FOR_APPROVAL,))

    # Forward resolution back to the agent holding the task
    if appr and appr.get("device_id"):
        await conn_mgr.send_to_agent(appr["device_id"], {
            "type": "approval.resolved",
            "approval_id": approval_id,
            "approved": resolution.approved,
        })

    return {"success": True, "approval_id": approval_id, "approved": resolution.approved}
