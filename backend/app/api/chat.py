"""
Chat REST API on the optional hub, served by the shared IntelligenceEngine.

The hub has no device tools here: actions on devices go through /api/tasks,
where policy, scopes and approvals apply. Conversation history is kept per
conversation_id; relevant memories come from the hub's hybrid memory store.
"""

import uuid
from typing import Any, Dict

from fastapi import APIRouter, Depends

from backend.app.core.auth import require_client
from backend.app.core.config import get_config
from backend.app.db.models import DBManager
from backend.app.memory.semantic_store import get_semantic_store
from backend.app.models.model_manager import get_model_manager
from intelligence.core import ConversationLog, IntelligenceEngine
from shared.protocols import ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"], dependencies=[Depends(require_client)])
db = DBManager()

_engine = None


def _device_context() -> str:
    devices = db.list_devices()
    if not devices:
        return "No other devices are registered with this hub."
    parts = [f"{d['name']} ({d['os_name']}, {d['status']}{', GPU ' + d['gpu_name'] if d.get('gpu_name') else ''})"
             for d in devices if d.get("status") != "revoked"]
    return "The user's devices: " + "; ".join(parts) + ". Device actions are run as tasks with the user's approval."


def get_engine() -> IntelligenceEngine:
    global _engine
    if _engine is None:
        _engine = IntelligenceEngine(
            router=get_model_manager().router,
            history=ConversationLog(get_config().data_dir / "hub_conversations.db"),
            memory=get_semantic_store().store,
        )
    return _engine


@router.post("")
def handle_chat(req: ChatRequest) -> Dict[str, Any]:
    engine = get_engine()
    engine.device_context = _device_context()
    conversation_id = req.conversation_id or f"conv-{uuid.uuid4().hex[:12]}"
    result = engine.respond(conversation_id, req.message)
    return {
        "reply": result.content,
        "ok": result.ok,
        "error": result.error,
        "model": result.model,
        "backend": result.backend,
        "conversation_id": conversation_id,
    }
