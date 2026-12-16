"""
Tasks REST API: create, inspect, cancel, and emergency-stop.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.auth import require_client
from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager
from backend.app.services.task_service import get_task_service
from shared.constants import TaskStatus
from shared.protocols import TaskCreateRequest

router = APIRouter(prefix="/api/tasks", tags=["tasks"], dependencies=[Depends(require_client)])
db = DBManager()
task_service = get_task_service()
conn_mgr = get_connection_manager()

_TERMINAL = {TaskStatus.COMPLETED.value, TaskStatus.FAILED.value, TaskStatus.CANCELLED.value}


@router.post("", response_model=Dict[str, Any])
async def create_task(req: TaskCreateRequest):
    if conn_mgr.emergency_stopped:
        raise HTTPException(status_code=423, detail="Emergency stop is active. Resume before creating tasks.")
    return await task_service.create_and_dispatch_task(req)


@router.get("", response_model=List[Dict[str, Any]])
def list_tasks(limit: int = 50):
    return db.list_tasks(limit=max(1, min(limit, 500)))


@router.post("/emergency-stop")
async def emergency_stop(client: Dict[str, Any] = Depends(require_client)):
    """Stop everything: every agent cancels running work and refuses new tasks until resumed."""
    conn_mgr.emergency_stopped = True
    cancelled = 0
    for task in db.list_tasks(limit=500):
        if task.get("status") not in _TERMINAL:
            db.update_task_status(task_id=task["task_id"], status=TaskStatus.CANCELLED, error="Emergency stop")
            cancelled += 1
    await conn_mgr.broadcast_to_agents({"type": "agent.emergency_stop"})
    await conn_mgr.broadcast_to_clients({"type": "system.emergency_stop", "active": True})
    db.record_audit(actor=client.get("sub", "client"), action="emergency_stop", risk_level="SAFE",
                    result="stopped", details=f"cancelled={cancelled}")
    return {"success": True, "cancelled_tasks": cancelled}


@router.post("/emergency-resume")
async def emergency_resume(client: Dict[str, Any] = Depends(require_client)):
    conn_mgr.emergency_stopped = False
    await conn_mgr.broadcast_to_agents({"type": "agent.resume"})
    await conn_mgr.broadcast_to_clients({"type": "system.emergency_stop", "active": False})
    db.record_audit(actor=client.get("sub", "client"), action="emergency_resume", risk_level="SAFE", result="resumed")
    return {"success": True}


@router.get("/{task_id}", response_model=Dict[str, Any])
def get_task(task_id: str):
    task = db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task


@router.post("/{task_id}/cancel")
async def cancel_task(task_id: str):
    task = db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    if task.get("status") in _TERMINAL:
        return {"success": False, "message": f"Task {task_id} is already {task['status']}."}
    db.update_task_status(task_id=task_id, status=TaskStatus.CANCELLED)
    delivered = False
    if task.get("assigned_device_id"):
        delivered = await conn_mgr.send_to_agent(task["assigned_device_id"], {"type": "task.cancel", "task_id": task_id})
    await conn_mgr.broadcast_to_clients({"type": "task.cancelled", "task_id": task_id})
    return {"success": True, "message": f"Task {task_id} cancelled.", "agent_notified": delivered}
