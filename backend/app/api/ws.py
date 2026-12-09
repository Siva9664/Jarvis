"""
Unified WebSocket Hub for Distributed Device Agents, Web Dashboard, and Android Mobile App.
"""

import json

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.app.core.auth import decode_token
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from backend.app.services.task_service import get_task_service
from shared.protocols import DeviceHeartbeat

router = APIRouter(tags=["websockets"])
conn_mgr = get_connection_manager()
db = DBManager()
task_service = get_task_service()

@router.websocket("/ws/agent")
async def websocket_agent_endpoint(websocket: WebSocket, token: str = Query(...)):
    payload = decode_token(token)
    if not payload or payload.get("role") != "agent":
        await websocket.close(code=1008) # Policy violation
        return

    device_id = payload.get("sub")
    await conn_mgr.register_agent_socket(device_id, websocket)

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
                await task_service.handle_agent_completion(task_id, success, result, error)

            elif msg_type == "approval.challenge":
                # Agent generated a challenge that requires user confirmation
                appr_id = data.get("approval_id")
                task_id = data.get("task_id")
                action_type = data.get("action_type")
                desc = data.get("description", "")
                pld = data.get("payload", {})
                diff = data.get("diff")
                # Evaluate policy for this operation payload
                from backend.app.policy.engine import evaluate as policy_evaluate
                decision = policy_evaluate(pld)
                # Create approval with hash and policy version from decision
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
                })

    except WebSocketDisconnect:
        conn_mgr.unregister_agent_socket(device_id)
        # Mark offline
        await conn_mgr.broadcast_to_clients({
            "type": "device.status_changed",
            "device_id": device_id,
            "status": "offline",
        })
    except Exception:
        conn_mgr.unregister_agent_socket(device_id)


@router.websocket("/ws/client")
async def websocket_client_endpoint(websocket: WebSocket, token: str = Query(default="")):
    # Allow client connection (e.g. Dashboard, Android)
    await conn_mgr.register_client_socket(websocket)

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
