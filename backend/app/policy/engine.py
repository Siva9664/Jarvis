"""Central Policy Engine for Balanced Autonomy"""

import hashlib
import json
from typing import Any, Dict

from backend.app.db.models import DBManager
from backend.app.policy.models import OPERATION_MODEL_MAP, PolicyDecision, RiskLevel

# Simple static policy definition (could be loaded from DB in future)
DEFAULT_POLICY = {
    "read_info": {"risk": RiskLevel.LEVEL_1, "allow": True},
    "install_package": {"risk": RiskLevel.LEVEL_2, "allow": False},
    "disk_format": {"risk": RiskLevel.LEVEL_3, "allow": False},
    "file_read": {"risk": RiskLevel.LEVEL_1, "allow": True},
    "shell_command": {"risk": RiskLevel.LEVEL_2, "allow": False},
    "file_write": {"risk": RiskLevel.LEVEL_2, "allow": False},
    "project_run": {"risk": RiskLevel.LEVEL_2, "allow": False},
    "gui_action": {"risk": RiskLevel.LEVEL_2, "allow": False},
    "file_delete": {"risk": RiskLevel.LEVEL_3, "allow": False},
    "admin_op": {"risk": RiskLevel.LEVEL_3, "allow": False},
    # Add more operation mappings as needed
}

def _hash_operation(payload: Dict[str, Any]) -> str:
    """Compute a stable SHA256 hash of the JSON representation of the operation payload.
    Used to bind approvals to an exact operation.
    """
    payload_str = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(payload_str.encode()).hexdigest()

def evaluate(operation_payload: Dict[str, Any]) -> PolicyDecision:
    """Evaluate an operation against the current policy.

    Parameters
    ----------
    operation_payload: dict
        The raw JSON payload sent by a client/agent. Must contain at least the fields
        required by the corresponding BaseOperation subclass.

    Returns
    -------
    PolicyDecision
        Decision object containing allow flag, approval requirement, risk level,
        policy version, and an operation hash.
    """
    # Determine operation type
    op_name = operation_payload.get("operation")
    if not op_name or op_name not in OPERATION_MODEL_MAP:
        raise ValueError(f"Unsupported or missing operation: {op_name}")

    # Validate payload using the Pydantic model for the operation
    model_cls = OPERATION_MODEL_MAP[op_name]
    # Instantiating validates the payload (raises pydantic.ValidationError on bad input).
    model_cls(**operation_payload)

    # Lookup policy rules (static for now)
    rule = DEFAULT_POLICY.get(op_name, {"risk": RiskLevel.LEVEL_3, "allow": False})
    risk = rule["risk"]
    allow = rule["allow"]
    requires_approval = not allow

    # Compute hash for approval binding
    op_hash = _hash_operation(operation_payload)

    decision = PolicyDecision(
        allow=allow,
        requires_approval=requires_approval,
        risk_level=risk,
        policy_version="v1.0",
        operation_hash=op_hash,
    )

    # Record audit entry
    db = DBManager()
    db.record_audit(
        actor=operation_payload.get("user_id", "unknown"),
        action="policy_evaluate",
        risk_level=risk.value,
        result="allow" if allow else "approval_required",
        device_id=operation_payload.get("device_id", "unknown"),
        details=json.dumps({"operation": op_name, "hash": op_hash}),
    )

    return decision
