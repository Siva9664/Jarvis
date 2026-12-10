"""
Tasks REST API Router.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.owner_auth import require_owner
from backend.app.db.models import DBManager
from backend.app.services.task_service import get_task_service
from shared.protocols import TaskCreateRequest

router = APIRouter(prefix="/api/tasks", tags=["tasks"], dependencies=[Depends(require_owner)])
db = DBManager()
task_service = get_task_service()

@router.post("", response_model=Dict[str, Any])
async def create_task(req: TaskCreateRequest):
    task = await task_service.create_and_dispatch_task(req)
    return task

@router.get("", response_model=List[Dict[str, Any]])
def list_tasks(limit: int = 50):
    return db.list_tasks(limit=limit)

@router.get("/{task_id}", response_model=Dict[str, Any])
def get_task(task_id: str):
    task = db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task

@router.post("/{task_id}/cancel", response_model=Dict[str, Any])
async def cancel_task(task_id: str):
    """Stop a task. Returns the task; it is CANCELLED only once its device confirms
    (CANCELLING meanwhile, CANCEL_UNCONFIRMED if the device cannot be reached).
    Owner session + CSRF are enforced by the router dependency."""
    task = await task_service.request_cancel(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task
