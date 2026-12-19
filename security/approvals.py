"""Signing the owner's answer to an approval request. `PolicyGate.accept` on the executing device checks it."""

from __future__ import annotations

from typing import Optional

from security.identity import DeviceIdentity
from shared.protocols import ApprovalRequest, ApprovalResponse


def sign_answer(identity: DeviceIdentity, approval_id: str, task_id: str, action_hash: str, approved: bool,
                pin: Optional[str] = None) -> ApprovalResponse:
    response = ApprovalResponse(approval_id=approval_id, task_id=task_id, action_hash=action_hash, approved=approved,
                                approver=identity.device_id, pin=pin)
    response.signature = identity.sign(response.signing_bytes())
    return response


def sign_approval(identity: DeviceIdentity, request: ApprovalRequest, approved: bool,
                  pin: Optional[str] = None) -> ApprovalResponse:
    """The owner's answer on this device, signed with this device's key for exactly this action."""
    return sign_answer(identity, request.approval_id, request.task_id, request.action_hash, approved, pin)
