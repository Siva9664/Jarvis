"""
Chat & Conversational Intelligence REST API router.
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends

from backend.app.core.owner_auth import require_owner
from backend.app.db.models import DBManager
from backend.app.models.model_manager import get_model_manager
from shared.protocols import ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"], dependencies=[Depends(require_owner)])
model_mgr = get_model_manager()
db = DBManager()

@router.post("")
def handle_chat(req: ChatRequest) -> Dict[str, Any]:
    # Retrieve user facts
    facts = db.list_facts()
    facts_str = "\n".join([f"- {f['key']}: {f['value']}" for f in facts]) if facts else "None"

    system_prompt = f"""You are JARVIS, a distributed personal AI operating system coordinator.
You control PC-1 (EndeavourOS / Wayland), PC-2 (Ubuntu / RTX 5070), and Android mobile.
USER PREFERENCES & KNOWLEDGE:
{facts_str}

Respond helpfully, concisely, and intelligently.
"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": req.message},
    ]

    resp = model_mgr.chat_complete(messages=messages)
    content = resp.get("message", {}).get("content", "Error communicating with local model.")
    return {
        "reply": content,
        "model": model_mgr.config.default_model,
        "conversation_id": req.conversation_id,
    }
