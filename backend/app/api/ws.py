"""
Unified WebSocket Hub for Distributed Device Agents, Web Dashboard, and Android Mobile App.
"""

import json
import logging

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from backend.app.core.auth import decode_token
from backend.app.db.models import DBManager
from backend.app.policy.engine import evaluate as policy_evaluate
from backend.app.policy.mapping import build_operation_payload
from backend.app.router.registry import get_connection_manager
from backend.app.services.task_service import get_task_service
from security.policy import action_hash, highest
from shared.constants import APPROVAL_TTL_SECONDS, RiskLevel
from shared.protocols import DeviceHeartbeat

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websockets"])
conn_mgr = get_connection_manager()
db = DBManager()
task_service = get_task_service()

async def _reject_challenge(
    websocket: WebSocket,
    device_id: str,
    data: dict,
    code: str,
    reason: str,
    risk_level: str = "UNKNOWN",
) -> None:
    """Reject one approval challenge without touching the agent socket.

    Best effort: store the approval as REJECTED and audit it (a DB failure here,
    e.g. an unknown task_id, is logged, not raised), then tell the agent with a
    structured `approval.rejected` message so its waiting task ends; dashboards get
    a negative `approval.resolved`.
    """
    appr_id = data.get("approval_id")
    task_id = data.get("task_id")
    try:
        db.create_approval(
            appr_id,
            task_id,
            device_id,
            data.get("action_type") or "UNKNOWN",
            data.get("description", ""),
            data.get("payload") or {},
            data.get("diff"),
        )
        db.resolve_approval(appr_id, False)
    except Exception:
        logger.exception("Could not store rejected approval %s", appr_id)
    try:
        db.record_audit(
            actor=f"agent:{device_id}",
            action="policy_evaluate",
            risk_level=risk_level,
            result="blocked" if code == "policy_blocked" else "error",
            device_id=device_id,
            details=json.dumps({"approval_id": appr_id, "code": code, "error": reason}),
        )
    except Exception:
        logger.exception("Could not audit rejected approval %s", appr_id)

    await websocket.send_text(json.dumps({
        "type": "approval.rejected",
        "approval_id": appr_id,
        "task_id": task_id,
        "code": code,
        "reason": reason,
    }))
    await conn_mgr.broadcast_to_clients(
        {"type": "approval.resolved", "approval_id": appr_id, "approved": False, "reason": reason}
    )


async def _handle_approval_challenge(websocket: WebSocket, device_id: str, data: dict) -> None:
    """Record an agent's approval challenge after a policy check.

    Any failure (unmapped action, invalid payload, engine or DB error) rejects
    only this action; the agent socket stays open.
    """
    appr_id = data.get("approval_id")
    task_id = data.get("task_id")
    action_type = data.get("action_type")
    desc = data.get("description", "")
    pld = data.get("payload") or {}
    diff = pld.get("diff") if isinstance(pld, dict) else None  # only what the approval is bound to is shown

    try:
        expires_in = min(APPROVAL_TTL_SECONDS, max(1, int(data.get("expires_in_seconds") or APPROVAL_TTL_SECONDS)))
        operation = build_operation_payload(
            action_type=action_type,
            tool_name=data.get("tool_name"),
            arguments=pld,
            device_id=device_id,
            user_id=f"agent:{device_id}",
        )
        decision = policy_evaluate(operation)
        # The device may know more (its own rules, untrusted content): its risk level can only raise the hub's.
        risk = highest(decision.risk_level, RiskLevel(data.get("risk_level") or RiskLevel.SAFE.value))
        digest = action_hash(str(data.get("tool_name") or ""), pld, str(task_id))  # of what the owner will see
        if data.get("action_hash") not in (None, digest):
            raise ValueError("the request does not describe the action it is for")
    except Exception as exc:
        await _reject_challenge(
            websocket, device_id, data, "policy_evaluation_failed", f"Policy evaluation failed: {exc}"
        )
        return

    if risk == RiskLevel.BLOCKED:
        await _reject_challenge(
            websocket, device_id, data, "policy_blocked",
            f"Blocked by policy: {operation['operation']}", RiskLevel.BLOCKED.value,
        )
        return

    try:
        db.create_approval(
            appr_id,
            task_id,
            device_id,
            action_type,
            desc,
            pld,
            diff,
            expires_seconds=expires_in,
            operation_hash=digest,
            policy_version=decision.policy_version,
            risk_level=risk.value,
            tool_name=data.get("tool_name"),
        )
    except Exception as exc:
        await _reject_challenge(
            websocket, device_id, data, "approval_store_failed", f"Could not store approval: {exc}"
        )
        return

    await conn_mgr.broadcast_to_clients({
        "type": "approval.challenge",
        "approval_id": appr_id,
        "task_id": task_id,
        "device_id": device_id,
        "action_type": action_type,
        "tool_name": data.get("tool_name"),
        "expires_in_seconds": expires_in,
        "description": desc,
        "payload": pld,
        "diff": diff,
        "operation_hash": digest,
        "policy_version": decision.policy_version,
        "risk_level": risk.value,
        "requires_pin": risk == RiskLevel.CONFIRM_PIN,
    })


def _owned_task(task_id, device_id: str) -> bool:
    """A device may only report on tasks assigned to it."""
    if not task_id:
        return False
    task = db.get_task(task_id)
    return bool(task) and task.get("assigned_device_id") == device_id


@router.websocket("/ws/agent")
async def websocket_agent_endpoint(websocket: WebSocket, token: str = Query(...)):
    payload = decode_token(token)
    if not payload or payload.get("role") != "agent":
        await websocket.close(code=1008)  # Policy violation
        return

    device_id = payload.get("sub")
    device = db.get_device(device_id)
    if not device or device.get("status") == "revoked":
        await websocket.close(code=1008)
        return
    await conn_mgr.register_agent_socket(device_id, websocket)

    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                data = json.loads(raw_text)
                if not isinstance(data, dict):
                    raise ValueError("message must be a JSON object")
                await _dispatch_agent_message(websocket, device_id, data)
            except (ValueError, ValidationError) as exc:
                # One malformed message must not drop the agent's connection.
                await websocket.send_text(json.dumps({"type": "error", "code": "bad_message", "message": str(exc)[:300]}))
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Agent socket %s failed", device_id)
    finally:
        if conn_mgr.unregister_agent_socket(device_id, websocket):
            await conn_mgr.broadcast_to_clients({
                "type": "device.status_changed",
                "device_id": device_id,
                "status": "offline",
            })


async def _dispatch_agent_message(websocket: WebSocket, device_id: str, data: dict) -> None:
    msg_type = data.get("type")

    if msg_type == "device.heartbeat":
        # The device id comes from the token, never from the message body.
        hb = DeviceHeartbeat(**{**data, "device_id": device_id})
        db.update_heartbeat(hb)
        await conn_mgr.broadcast_to_clients({
            "type": "device.telemetry",
            "device_id": device_id,
            "metrics": hb.metrics.model_dump(),
        })

    elif msg_type in ("task.output_stream", "task.completed"):
        task_id = data.get("task_id")
        if not _owned_task(task_id, device_id):
            db.record_audit(actor=f"agent:{device_id}", action=msg_type, risk_level="BLOCKED",
                            result="denied", device_id=device_id, details=f"task_id={task_id} not assigned to device")
            await websocket.send_text(json.dumps({
                "type": "error", "code": "task_not_owned", "task_id": task_id,
                "message": "Task is not assigned to this device.",
            }))
            return
        if msg_type == "task.output_stream":
            content = str(data.get("content", ""))[:64_000]
            await task_service.handle_agent_output(task_id, data.get("stream", "stdout"), content, device_id)
        else:
            await task_service.handle_agent_completion(
                task_id, bool(data.get("success", False)), data.get("result") or {}, data.get("error")
            )

    elif msg_type == "approval.challenge":
        await _handle_approval_challenge(websocket, device_id, data)

    elif msg_type in ("approval.result", "approval.closed"):
        approval_id = str(data.get("approval_id"))
        if (db.get_approval(approval_id) or {}).get("device_id") != device_id:
            return  # a device only speaks for its own approvals
        if msg_type == "approval.result":
            conn_mgr.approval_result(approval_id, data)
        elif db.close_approval(approval_id, data.get("approved") is True):
            await conn_mgr.broadcast_to_clients({"type": "approval.resolved", "approval_id": approval_id,
                                                 "approved": data.get("approved") is True})


@router.websocket("/ws/client")
async def websocket_client_endpoint(websocket: WebSocket, token: str = Query(default="")):
    payload = decode_token(token)
    if not payload or payload.get("role") != "client":
        await websocket.close(code=1008)
        return
    await conn_mgr.register_client_socket(websocket)

    try:
        devices = db.list_devices()
        for d in devices:
            d["ws_connected"] = conn_mgr.is_agent_connected(d["device_id"])
        await websocket.send_text(json.dumps({
            "type": "snapshot",
            "devices": devices,
            "tasks": db.list_tasks(limit=20),
            "pending_approvals": db.list_pending_approvals(),
            "emergency_stopped": conn_mgr.emergency_stopped,
        }))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Client socket failed")
    finally:
        conn_mgr.unregister_client_socket(websocket)
