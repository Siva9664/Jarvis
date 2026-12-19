"""
Model management REST API router.
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.app.core.auth import require_client
from backend.app.models.model_manager import get_model_manager

router = APIRouter(prefix="/api/models", tags=["models"], dependencies=[Depends(require_client)])
model_mgr = get_model_manager()


class ModelSwitchRequest(BaseModel):
    model: str


@router.get("/status", response_model=Dict[str, Any])
def get_status():
    return model_mgr.get_ollama_status()


@router.post("/select")
def select_model(req: ModelSwitchRequest):
    available = model_mgr.list_models()
    if req.model not in available:
        raise HTTPException(status_code=400, detail=f"Model '{req.model}' is not installed. Available: {available}")
    model_mgr.set_active_model(req.model)
    return {"success": True, "active_model": req.model}


@router.post("/rollback")
def rollback_model():
    """Restore the previously active model (e.g. after a failed upgrade)."""
    try:
        name = model_mgr.rollback()
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"success": True, "active_model": name}
