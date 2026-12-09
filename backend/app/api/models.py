"""
Model management REST API router.
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.app.core.config import get_config
from backend.app.core.owner_auth import require_owner
from backend.app.models.model_manager import get_model_manager

router = APIRouter(prefix="/api/models", tags=["models"], dependencies=[Depends(require_owner)])
model_mgr = get_model_manager()

class ModelSwitchRequest(BaseModel):
    model: str

@router.get("/status", response_model=Dict[str, Any])
def get_status():
    return model_mgr.get_ollama_status()

@router.post("/select")
def select_model(req: ModelSwitchRequest):
    cfg = get_config()
    cfg.default_model = req.model
    return {"success": True, "active_model": req.model}
