"""
Hub model manager: a thin layer over `intelligence.inference.InferenceRouter`.

Fallback order is the active model, then *smaller* local models
(JARVIS_FALLBACK_MODELS), never a larger one: if the main model timed out, a
bigger one will not do better. Failures raise; they are never returned as if
the assistant had said them.
"""

import os
import threading
from typing import Any, Dict, List, Optional

from backend.app.core.config import get_config
from intelligence.inference.base import ChatResult
from intelligence.inference.router import InferenceRouter, ModelTarget, build_default_router


class ModelManager:
    def __init__(self, router: Optional[InferenceRouter] = None):
        self.config = get_config()
        fallbacks = [m.strip() for m in os.getenv("JARVIS_FALLBACK_MODELS", "qwen3.5:2b,qwen3.5:0.8b").split(",")
                     if m.strip()]
        self.router = router or build_default_router(
            self.config.ollama_url,
            chat_models=[self.config.default_model] + [m for m in fallbacks if m != self.config.default_model],
            reasoning_models=[self.config.reasoning_model],
        )
        self._lock = threading.Lock()

    @property
    def active_model(self) -> str:
        return self.config.default_model

    def get_ollama_status(self) -> Dict[str, Any]:
        status = self.router.status()
        ollama = status["backends"].get("ollama", {})
        return {
            "online": bool(ollama.get("online")),
            "url": self.config.ollama_url,
            "active_model": self.active_model,
            "available_models": ollama.get("models", []),
            "routes": status["routes"],
            "backends": status["backends"],
        }

    def list_models(self) -> List[str]:
        self.router.invalidate()
        return self.get_ollama_status()["available_models"]

    def set_active_model(self, model: str) -> None:
        """Dynamic switching: the chosen model leads; previous chat targets stay as fallbacks."""
        with self._lock:
            self.config.default_model = model
            rest = [t for t in self.router.routes.get("chat", []) if t.model != model]
            route = [ModelTarget("ollama", model)] + rest
            self.router.set_route("chat", route)
            self.router.set_route("tools", route)

    def chat(self, messages: List[Dict[str, Any]], task: str = "chat",
             tools: Optional[List[Dict[str, Any]]] = None) -> ChatResult:
        return self.router.chat(messages, task=task, tools=tools, options={"temperature": 0.2})


_model_manager = None


def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
