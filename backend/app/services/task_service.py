"""
Task Lifecycle & Orchestration Service.
Manages distributed task states, approval challenges, device dispatch, and result capture.
"""

import uuid
from typing import Dict, Any, Optional
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from backend.app.router.device_router import get_device_router
from shared.constants import TaskStatus, ActionType, EventType
from shared.protocols import TaskCreateRequest, TaskDispatchMessage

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

    async def handle_agent_completion(self, task_id: str, success: bool, result: Dict[str, Any], error: Optional[str] = None):
        """Updates task state to COMPLETED or FAILED and informs clients."""
        final_status = TaskStatus.COMPLETED if success else TaskStatus.FAILED
        self.db.update_task_status(task_id=task_id, status=final_status, result=result, error=error)
        self.db.add_task_event(
            task_id=task_id,
            event_type=EventType.STATUS_CHANGE.value,
            payload={"status": final_status.value, "result": result, "error": error},
        )
        await self.conn_mgr.broadcast_to_clients({
            "type": "task.completed" if success else "task.failed",
            "task_id": task_id,
            "status": final_status.value,
            "result": result,
            "error": error,
        })

_task_service = None

def get_task_service() -> TaskService:
    global _task_service
    if _task_service is None:
        _task_service = TaskService()
    return _task_service
