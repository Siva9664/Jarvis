"""
Task Lifecycle & Orchestration Service.
Manages distributed task states, approval challenges, device dispatch, and result capture.
"""

import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

from backend.app.db.models import DBManager
from backend.app.router.device_router import get_device_router
from backend.app.router.registry import get_connection_manager
from shared.constants import TERMINAL_TASK_STATUSES, ActionType, CancelOutcome, EventType, TaskStatus
from shared.protocols import TaskCancelAck, TaskCancelRequest, TaskCreateRequest

logger = logging.getLogger(__name__)

# How long the hub waits for a device to confirm a stop before showing "Stop unconfirmed".
# The agent's own budget is a 5 s SIGTERM grace + up to 5 s after SIGKILL, so this leaves margin
# for a slow link.
CANCEL_ACK_TIMEOUT_SECONDS = 30.0

# Work may be running (or about to run) on the assigned device in these states.
ON_DEVICE_STATUSES = (
    TaskStatus.EXECUTING,
    TaskStatus.WAITING_FOR_APPROVAL,
    TaskStatus.VERIFYING,
)
# The task never reached a device, so stopping it needs no confirmation.
NOT_STARTED_STATUSES = (TaskStatus.CREATED, TaskStatus.PLANNING, TaskStatus.WAITING_FOR_DEVICE)
STOP_PENDING_STATUSES = (TaskStatus.CANCELLING, TaskStatus.CANCEL_UNCONFIRMED)
NON_TERMINAL_STATUSES = tuple(s for s in TaskStatus if s not in TERMINAL_TASK_STATUSES)


class TaskService:
    def __init__(self):
        self.db = DBManager()
        self.conn_mgr = get_connection_manager()
        self.router = get_device_router()

    async def create_and_dispatch_task(self, req: TaskCreateRequest) -> Dict[str, Any]:
        task_id = f"task-{uuid.uuid4().hex[:8]}"
        session_id = req.session_id or f"sess-{uuid.uuid4().hex[:6]}"

        # Record task in CREATED status
        task = self.db.create_task(
            task_id=task_id,
            session_id=session_id,
            title=req.title,
            description=req.description,
            project_path=req.project_path,
            command=req.command,
            status=TaskStatus.PLANNING,
        )

        await self.conn_mgr.broadcast_to_clients({
            "type": "task.created",
            "task": task,
        })

        # Step 2: Intelligent Device Selection
        chosen_device_id, reasoning = self.router.select_device(
            required_capabilities=req.required_capabilities,
            requires_gpu=req.requires_gpu,
            preferred_device_id=req.target_device_id,
            project_path=req.project_path,
        )

        if not chosen_device_id:
            self.db.update_task_status(
                task_id=task_id,
                status=TaskStatus.WAITING_FOR_DEVICE,
                error=reasoning,
            )
            await self.conn_mgr.broadcast_to_clients({
                "type": "task.waiting_for_device",
                "task_id": task_id,
                "reason": reasoning,
            })
            return self.db.get_task(task_id)

        # Update assigned device
        self.db.update_task_status(
            task_id=task_id,
            status=TaskStatus.EXECUTING,
            device_id=chosen_device_id,
        )
        self.db.add_task_event(
            task_id=task_id,
            event_type=EventType.STATUS_CHANGE.value,
            payload={"status": "EXECUTING", "device_id": chosen_device_id, "reasoning": reasoning},
            device_id=chosen_device_id,
        )

        # Dispatch to agent over WebSocket
        dispatch_msg = {
            "type": "task.dispatch",
            "task_id": task_id,
            "title": req.title,
            "action_type": ActionType.PROJECT_RUN.value if req.project_path else ActionType.SHELL_COMMAND.value,
            "tool_name": "run_and_fix_project" if req.project_path else "run_shell_command",
            "arguments": {
                "project_path": req.project_path,
                "command": req.command,
            },
        }

        sent = await self.conn_mgr.send_to_agent(chosen_device_id, dispatch_msg)
        if not sent:
            self.db.update_task_status(
                task_id=task_id,
                status=TaskStatus.WAITING_FOR_DEVICE,
                error=f"Agent '{chosen_device_id}' socket disconnected during dispatch.",
            )

        await self.conn_mgr.broadcast_to_clients({
            "type": "task.dispatched",
            "task_id": task_id,
            "device_id": chosen_device_id,
            "reasoning": reasoning,
        })

        return self.db.get_task(task_id)

    async def handle_agent_output(self, task_id: str, stream: str, content: str, device_id: str):
        """Processes live output from agent and broadcasts to active UI clients."""
        self.db.add_task_event(
            task_id=task_id,
            event_type=EventType.OUTPUT_STREAM.value,
            payload={"stream": stream, "content": content},
            device_id=device_id,
        )
        await self.conn_mgr.broadcast_to_clients({
            "type": "task.output_stream",
            "task_id": task_id,
            "stream": stream,
            "content": content,
            "device_id": device_id,
        })

    async def handle_agent_completion(
        self,
        task_id: str,
        success: bool,
        result: Dict[str, Any],
        error: Optional[str] = None,
        device_id: Optional[str] = None,
    ) -> bool:
        """Record a device's real result (COMPLETED / FAILED).

        A result arriving while a stop is pending wins: the task really finished.
        A result for a task that is already terminal (e.g. a late or duplicate
        message after a confirmed stop) is ignored, so terminal states never change.
        """
        task = self.db.get_task(task_id)
        if task is None:
            return False
        if device_id is not None and task.get("assigned_device_id") not in (None, device_id):
            self._audit_wrong_device(device_id, task, "task.completed")
            return False
        final_status = TaskStatus.COMPLETED if success else TaskStatus.FAILED
        fields: Dict[str, Any] = {"result": result, "error": error}
        if task["status"] in (s.value for s in STOP_PENDING_STATUSES):
            fields["cancel_outcome"] = CancelOutcome.ALREADY_FINISHED.value
            fields["cancel_detail"] = "The task finished on the device before the stop took effect."
        if not self.db.transition_task(task_id, final_status, NON_TERMINAL_STATUSES, **fields):
            self.db.add_task_event(
                task_id, EventType.STATUS_CHANGE.value,
                {"ignored": "late_completion", "reported_status": final_status.value, "status": task["status"]},
                device_id=device_id,
            )
            return False
        self.db.add_task_event(
            task_id=task_id,
            event_type=EventType.STATUS_CHANGE.value,
            payload={"status": final_status.value, "result": result, "error": error},
            device_id=device_id,
        )
        await self.conn_mgr.broadcast_to_clients({
            "type": "task.completed" if success else "task.failed",
            "task_id": task_id,
            "status": final_status.value,
            "result": result,
            "error": error,
        })
        await self._broadcast_task(task_id)
        return True

    # --- Per-task stop ------------------------------------------------------

    async def _broadcast_task(self, task_id: str) -> None:
        await self.conn_mgr.broadcast_to_clients({"type": "task.updated", "task": self.db.get_task(task_id)})

    def _audit_wrong_device(self, device_id: str, task: Dict[str, Any], message: str) -> None:
        logger.warning("Ignoring %s for %s from %s (assigned to %s)",
                       message, task["task_id"], device_id, task.get("assigned_device_id"))
        self.db.record_audit(
            actor=f"agent:{device_id}", action=message, risk_level="UNKNOWN", result="rejected_wrong_device",
            device_id=device_id,
            details=json.dumps({"task_id": task["task_id"], "assigned_device_id": task.get("assigned_device_id")}),
        )

    async def _send_cancel(self, task: Dict[str, Any]) -> bool:
        """Send (or resend) the stop to the task's device. CANCELLING if delivered, else CANCEL_UNCONFIRMED."""
        task_id, device_id = task["task_id"], task["assigned_device_id"]
        msg = TaskCancelRequest(task_id=task_id, cancel_id=f"cancel-{uuid.uuid4().hex[:8]}")
        sent = await self.conn_mgr.send_to_agent(device_id, msg.model_dump())
        if sent:
            self.db.transition_task(task_id, TaskStatus.CANCELLING, STOP_PENDING_STATUSES, cancel_sent_at=time.time())
        else:
            self.db.transition_task(
                task_id, TaskStatus.CANCEL_UNCONFIRMED, STOP_PENDING_STATUSES,
                cancel_detail=f"Device '{device_id}' is not connected; the stop will be re-sent when it reconnects.",
            )
        self.db.add_task_event(task_id, EventType.STATUS_CHANGE.value,
                               {"cancel_sent": sent, "cancel_id": msg.cancel_id}, device_id=device_id)
        return sent

    async def request_cancel(self, task_id: str, actor: str = "owner") -> Optional[Dict[str, Any]]:
        """Owner pressed Stop. Persist the request first, then ask the assigned device.

        Idempotent: a repeated Stop on a finished task changes nothing; on a task
        already stopping it does not reset the request; on "Stop unconfirmed" it
        retries. The task is only CANCELLED once the device confirms (see
        handle_cancel_ack), or right away if it never reached a device.
        """
        task = self.db.get_task(task_id)
        if task is None:
            return None
        status = TaskStatus(task["status"])
        now_iso = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())

        if status in TERMINAL_TASK_STATUSES or status == TaskStatus.CANCELLING:
            return task

        if status in NOT_STARTED_STATUSES:
            if self.db.transition_task(
                task_id, TaskStatus.CANCELLED, NOT_STARTED_STATUSES, cancel_requested_at=now_iso,
                cancel_outcome=CancelOutcome.NOT_RUNNING.value,
                cancel_detail="Stopped before it was sent to a device; nothing ran.",
            ):
                self.db.record_audit(actor=actor, action="task_cancel", risk_level="SAFE", result="cancelled_not_started",
                                     device_id=task.get("assigned_device_id"), details=task_id)
                await self._broadcast_task(task_id)
            return self.db.get_task(task_id)

        if not task.get("assigned_device_id"):
            # On-device status without a device should not happen; never claim a stop we cannot confirm.
            self.db.transition_task(task_id, TaskStatus.CANCEL_UNCONFIRMED, ON_DEVICE_STATUSES,
                                    cancel_requested_at=now_iso, cancel_detail="Task has no assigned device.")
            await self._broadcast_task(task_id)
            return self.db.get_task(task_id)

        # 1. Persist the stop request before anything is sent.
        moved = self.db.transition_task(
            task_id, TaskStatus.CANCELLING, (*ON_DEVICE_STATUSES, TaskStatus.CANCEL_UNCONFIRMED),
            cancel_requested_at=now_iso, cancel_detail="Waiting for the device to confirm the stop.",
        )
        if not moved:  # raced with a completion or another stop
            return self.db.get_task(task_id)
        self.db.record_audit(actor=actor, action="task_cancel", risk_level="SAFE", result="requested",
                             device_id=task["assigned_device_id"], details=task_id)
        # 2. A late approval must not start the task.
        for approval_id in self.db.reject_pending_approvals_for_task(task_id):
            await self.conn_mgr.broadcast_to_clients({
                "type": "approval.resolved", "approval_id": approval_id, "approved": False,
                "reason": "Task was stopped.",
            })
        await self._broadcast_task(task_id)
        # 3. Ask the device.
        await self._send_cancel(self.db.get_task(task_id))
        await self._broadcast_task(task_id)
        return self.db.get_task(task_id)

    async def handle_cancel_ack(self, device_id: str, data: Dict[str, Any]) -> bool:
        """A device answered a stop request. Only the task's assigned device is believed."""
        try:
            ack = TaskCancelAck(**data)
        except Exception:
            logger.warning("Malformed task.cancel_ack from %s", device_id)
            return False
        task = self.db.get_task(ack.task_id)
        if task is None:
            return False
        if task.get("assigned_device_id") != device_id:
            self._audit_wrong_device(device_id, task, "task.cancel_ack")
            return False

        detail = ack.detail or ack.outcome.value
        pids = f" Verified exited: PIDs {', '.join(map(str, ack.pids))}." if ack.pids else ""
        if ack.outcome == CancelOutcome.ALREADY_FINISHED and ack.success is not None:
            changed = await self.handle_agent_completion(
                ack.task_id, ack.success, ack.result or {}, ack.error, device_id=device_id
            )
        elif ack.outcome in (CancelOutcome.STOPPED, CancelOutcome.NOT_RUNNING, CancelOutcome.ALREADY_FINISHED):
            changed = self.db.transition_task(
                ack.task_id, TaskStatus.CANCELLED, NON_TERMINAL_STATUSES, require_cancel_requested=True,
                cancel_outcome=ack.outcome.value, cancel_detail=detail + pids,
            )
        else:  # CANNOT_INTERRUPT / KILL_FAILED: be honest, keep waiting for the real result
            changed = self.db.transition_task(
                ack.task_id, TaskStatus.CANCEL_UNCONFIRMED, STOP_PENDING_STATUSES,
                cancel_outcome=ack.outcome.value, cancel_detail=detail + pids,
            )
        self.db.add_task_event(ack.task_id, EventType.STATUS_CHANGE.value,
                               {"cancel_ack": ack.outcome.value, "applied": changed, "pids": ack.pids},
                               device_id=device_id)
        if changed:
            self.db.record_audit(actor=f"agent:{device_id}", action="task_cancel_ack", risk_level="SAFE",
                                 result=ack.outcome.value, device_id=device_id, details=ack.task_id)
            await self._broadcast_task(ack.task_id)
        return changed

    async def on_agent_connected(self, device_id: str) -> int:
        """Re-send pending stops after a reconnect. Never re-dispatches (no rerun)."""
        pending = self.db.list_tasks_with_status(STOP_PENDING_STATUSES, device_id=device_id)
        for task in pending:
            await self._send_cancel(task)
            await self._broadcast_task(task["task_id"])
        return len(pending)

    async def on_agent_disconnected(self, device_id: str) -> int:
        """Lost contact: a stop that was awaiting confirmation is now unconfirmed."""
        changed = 0
        for task in self.db.list_tasks_with_status((TaskStatus.CANCELLING,), device_id=device_id):
            if self.db.transition_task(
                task["task_id"], TaskStatus.CANCEL_UNCONFIRMED, (TaskStatus.CANCELLING,),
                cancel_detail="Lost contact with the device before it confirmed the stop.",
            ):
                changed += 1
                await self._broadcast_task(task["task_id"])
        return changed

    async def sweep_unconfirmed_cancels(self, timeout_seconds: float = CANCEL_ACK_TIMEOUT_SECONDS) -> int:
        """CANCELLING for too long without an ack -> CANCEL_UNCONFIRMED."""
        changed = 0
        now = time.time()
        for task in self.db.list_tasks_with_status((TaskStatus.CANCELLING,)):
            sent_at = task.get("cancel_sent_at") or 0
            if now - sent_at >= timeout_seconds and self.db.transition_task(
                task["task_id"], TaskStatus.CANCEL_UNCONFIRMED, (TaskStatus.CANCELLING,),
                cancel_detail=f"The device did not confirm the stop within {int(timeout_seconds)} s.",
            ):
                changed += 1
                await self._broadcast_task(task["task_id"])
        return changed

_task_service = None

def get_task_service() -> TaskService:
    global _task_service
    if _task_service is None:
        _task_service = TaskService()
    return _task_service
