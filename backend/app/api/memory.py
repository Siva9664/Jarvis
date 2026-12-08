"""
Memory REST API router.
"""

from typing import Any, Dict, List

from fastapi import APIRouter
from pydantic import BaseModel

from backend.app.db.models import DBManager

router = APIRouter(prefix="/api/memory", tags=["memory"])
db = DBManager()

class FactRequest(BaseModel):
    key: str
    value: str
    category: str = "general"

@router.get("/facts", response_model=List[Dict[str, Any]])
def list_facts():
    return db.list_facts()

@router.post("/facts")
def save_fact(req: FactRequest):
    db.set_fact(req.key, req.value, req.category)
    return {"success": True, "key": req.key, "value": req.value}

@router.get("/facts/search")
def search_facts(q: str):
    return db.search_facts(q)
