"""
Unified WebSocket Hub for Distributed Device Agents, Web Dashboard, and Android Mobile App.
"""

import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.core.auth import decode_token
from backend.app.core.owner_auth import SESSION_COOKIE, lookup_session, origin_allowed
from backend.app.db.models import DBManager
from backend.app.policy.engine import evaluate as policy_evaluate
from backend.app.policy.mapping import build_operation_payload
from backend.app.router.registry import get_connection_manager
from backend.app.services.task_service import get_task_service
from shared.constants import RiskLevel, TaskStatus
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
    structured error plus a negative `approval.resolved` so its waiting task ends.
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
        "type": "error",
        "code": code,
        "approval_id": appr_id,
        "task_id": task_id,
        "message": reason,
    }))
    resolved = {"type": "approval.resolved", "approval_id": appr_id, "approved": False, "reason": reason}
    await websocket.send_text(json.dumps(resolved))
    await conn_mgr.broadcast_to_clients(resolved)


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
    diff = data.get("diff")

    # A stopped (or stopping) task must never be started by a fresh approval.
    task = db.get_task(task_id) if task_id else None
    if task and task["status"] in (TaskStatus.CANCELLING.value, TaskStatus.CANCEL_UNCONFIRMED.value,
                                   TaskStatus.CANCELLED.value):
        await _reject_challenge(websocket, device_id, data, "task_cancelled", "The task was stopped.")
        return

    try:
        operation = build_operation_payload(
            action_type=action_type,
            tool_name=data.get("tool_name"),
            arguments=pld,
            device_id=device_id,
            user_id=f"agent:{device_id}",
        )
        decision = policy_evaluate(operation)
    except Exception as exc:
        await _reject_challenge(
            websocket, device_id, data, "policy_evaluation_failed", f"Policy evaluation failed: {exc}"
        )
        return

    if decision.risk_level == RiskLevel.BLOCKED:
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
            operation_hash=decision.operation_hash,
            policy_version=decision.policy_version,
        )
    except Exception as exc:
        await _reject_challenge(
            websocket, device_id, data, "approval_store_failed", f"Could not store approval: {exc}"
        )
        return

    db.transition_task(task_id, TaskStatus.WAITING_FOR_APPROVAL, (TaskStatus.EXECUTING,))
    await conn_mgr.broadcast_to_clients({
        "type": "approval.challenge",
        "approval_id": appr_id,
        "task_id": task_id,
        "device_id": device_id,
        "action_type": action_type,
        "description": desc,
        "payload": pld,
        "diff": diff,
        "operation_hash": decision.operation_hash,
        "policy_version": decision.policy_version,
        "risk_level": decision.risk_level.value,
        "requires_pin": decision.requires_pin,
    })


def _bearer_token(websocket: WebSocket) -> str:
    """Agent JWT from the `Authorization: Bearer` header (never the URL, which ends up in logs)."""
    auth = websocket.headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


@router.websocket("/ws/agent")
async def websocket_agent_endpoint(websocket: WebSocket):
    payload = decode_token(_bearer_token(websocket))
    if not payload or payload.get("role") != "agent":
        await websocket.close(code=1008) # Policy violation
        return

    device_id = payload.get("sub")
    await conn_mgr.register_agent_socket(device_id, websocket)
    # Reconcile: any stop still awaiting this device's confirmation is re-sent (never a rerun).
    await task_service.on_agent_connected(device_id)

    try:
        while True:
            raw_text = await websocket.receive_text()
            data = json.loads(raw_text)
            msg_type = data.get("type")

            if msg_type == "device.heartbeat":
                hb = DeviceHeartbeat(**data)
                db.update_heartbeat(hb)
                # Broadcast heartbeat metrics to UI dashboards
                await conn_mgr.broadcast_to_clients({
                    "type": "device.telemetry",
                    "device_id": hb.device_id,
                    "metrics": hb.metrics.model_dump(),
                })

            elif msg_type == "task.output_stream":
                task_id = data.get("task_id")
                stream = data.get("stream", "stdout")
                content = data.get("content", "")
                await task_service.handle_agent_output(task_id, stream, content, device_id)

            elif msg_type == "task.completed":
                task_id = data.get("task_id")
                success = data.get("success", False)
                result = data.get("result", {})
                error = data.get("error")
                await task_service.handle_agent_completion(task_id, success, result, error, device_id=device_id)

            elif msg_type == "task.cancel_ack":
                await task_service.handle_cancel_ack(device_id, data)

            elif msg_type == "approval.challenge":
                await _handle_approval_challenge(websocket, device_id, data)

    except WebSocketDisconnect:
        conn_mgr.unregister_agent_socket(device_id, websocket)
        # Mark offline
        await conn_mgr.broadcast_to_clients({
            "type": "device.status_changed",
            "device_id": device_id,
            "status": "offline",
        })
        if not conn_mgr.is_agent_connected(device_id):  # not already replaced by a reconnect
            await task_service.on_agent_disconnected(device_id)
    except Exception:
        logger.exception("Agent socket for %s failed", device_id)
        conn_mgr.unregister_agent_socket(device_id, websocket)
        if not conn_mgr.is_agent_connected(device_id):  # not already replaced by a reconnect
            await task_service.on_agent_disconnected(device_id)


@router.websocket("/ws/client")
async def websocket_client_endpoint(websocket: WebSocket):
    # Dashboard / phone: the browser Origin must be allowed and the owner session
    # cookie valid *before* the handshake completes, so nothing is ever sent to an
    # anonymous or cross-site socket. Closing before accept answers HTTP 403.
    session = lookup_session(websocket.cookies.get(SESSION_COOKIE))
    if not origin_allowed(websocket.headers.get("origin")) or session is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    conn_mgr.register_client_socket(websocket, session.token_hash)

    try:
        # Send initial snapshot of devices, tasks, and pending approvals
        devices = db.list_devices()
        for d in devices:
            d["ws_connected"] = conn_mgr.is_agent_connected(d["device_id"])
        tasks = db.list_tasks(limit=20)
        approvals = db.list_pending_approvals()

        await websocket.send_text(json.dumps({
            "type": "snapshot",
            "devices": devices,
            "tasks": tasks,
            "pending_approvals": approvals,
        }))

        while True:
            # Keep the socket open; client pings/commands are not handled yet
            await websocket.receive_text()

    except WebSocketDisconnect:
        conn_mgr.unregister_client_socket(websocket)
    except Exception:
        conn_mgr.unregister_client_socket(websocket)
