"""
Interactive approval challenges REST API.

Approvals are bound to the exact operation (operation_hash) by the policy
engine. CONFIRM_PIN approvals additionally require the owner's PIN, checked by
a rate-limited Argon2id check. Expired approvals cannot be resolved.

The hub signs the answer, and the device checks it (signature, action, expiry,
PIN) with its own policy gate: the hub can pass on a "yes", not decide one.
"""

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.auth import require_client
from backend.app.core.identity import hub_identity
from backend.app.db.models import DBManager
from backend.app.policy.pin import verify_pin
from backend.app.router.registry import get_connection_manager
from security.approvals import sign_answer
from shared.constants import RiskLevel
from shared.protocols import ApprovalResolution

router = APIRouter(prefix="/api/approvals", tags=["approvals"], dependencies=[Depends(require_client)])
db = DBManager()
conn_mgr = get_connection_manager()
DEVICE_REPLY_SECONDS = 10.0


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
        if not await asyncio.to_thread(verify_pin, resolution.pin or ""):  # slow on purpose
            db.record_audit(actor=actor, action="approval_resolve", risk_level=RiskLevel.CONFIRM_PIN.value,
                            result="pin_rejected", device_id=appr.get("device_id"),
                            details=f"approval_id={approval_id}")
            raise HTTPException(status_code=403, detail="PIN required or incorrect (or temporarily locked).")

    if not db.resolve_approval(approval_id, resolution.approved):
        raise HTTPException(status_code=400, detail="Approval already resolved, expired, or not found.")

    result = await _tell_device(appr, resolution)
    accepted = bool(result and result.get("accepted"))
    problem = "" if accepted else str(result.get("reason")) if result else "the device did not answer"
    if resolution.approved and not accepted:
        # Not approved as long as the device has not taken it. Without a reply it may still be waiting.
        still_open = (result is None or bool(result.get("open"))) and db.reopen_approval(approval_id)
        db.record_audit(actor=actor, action="approval_resolve", risk_level=appr.get("risk_level") or "UNKNOWN",
                        result="refused_by_device" if result else "not_delivered", device_id=appr.get("device_id"),
                        details=f"approval_id={approval_id} reason={problem}")
        if not still_open:
            db.reopen_approval(approval_id)
            db.close_approval(approval_id, False)
            await conn_mgr.broadcast_to_clients({"type": "approval.resolved", "approval_id": approval_id,
                                                 "approved": False, "reason": problem})
        raise HTTPException(status_code=409, detail=f"Not approved: {problem}.")

    db.record_audit(actor=actor, action="approval_resolve", risk_level=appr.get("risk_level") or "UNKNOWN",
                    result="approved" if resolution.approved else "rejected", device_id=appr.get("device_id"),
                    details=f"approval_id={approval_id} hash={appr.get('operation_hash')}")
    await conn_mgr.broadcast_to_clients({"type": "approval.resolved", "approval_id": approval_id,
                                         "approved": resolution.approved, "reason": resolution.reason})
    return {"success": True, "approval_id": approval_id, "approved": resolution.approved}


async def _tell_device(appr: Dict[str, Any], resolution: ApprovalResolution) -> Optional[Dict[str, Any]]:
    needs_pin = resolution.approved and appr.get("risk_level") == RiskLevel.CONFIRM_PIN.value
    response = sign_answer(hub_identity(), appr["approval_id"], str(appr["task_id"]), appr.get("operation_hash") or "",
                           resolution.approved, resolution.pin if needs_pin else None)
    return await conn_mgr.answer_approval(appr.get("device_id") or "", response.model_dump(), DEVICE_REPLY_SECONDS)
