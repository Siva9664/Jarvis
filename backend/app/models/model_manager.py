"""
Hub model manager: a thin adapter over the shared `intelligence.runtime.IntelligenceRuntime`.

The hub picks, switches and rolls back models exactly like every other device:
the registry's active model first, then the best installed model for this
hardware, then smaller fallbacks (never larger). Failures raise; they are
never returned as if the assistant had said them.
"""

from typing import Any, Dict, List, Optional

from backend.app.core.config import get_config
from intelligence.inference.base import ChatResult
from intelligence.registry import RegistryError
from intelligence.runtime import IntelligenceRuntime


class ModelManager:
    def __init__(self, runtime: Optional[IntelligenceRuntime] = None):
        self.config = get_config()
        self.runtime = runtime or IntelligenceRuntime(self.config.data_dir / "intelligence",
                                                      ollama_url=self.config.ollama_url)

    @property
    def router(self):
        return self.runtime.router

    @property
    def active_model(self) -> str:
        chat = self.router.routes.get("chat") or []
        return chat[0].model if chat else self.config.default_model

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
            "profile": self.runtime.profile.value,
        }

    def list_models(self) -> List[str]:
        self.router.invalidate()
        return self.get_ollama_status()["available_models"]

    def set_active_model(self, model: str) -> None:
        """Owner switch: recorded in the registry so it can be rolled back."""
        self.runtime.switch_model(model, backend="ollama", ref=model)

    def rollback(self) -> str:
        try:
            return self.runtime.rollback().name
        except RegistryError as exc:
            raise ValueError(str(exc)) from exc

    def chat(self, messages: List[Dict[str, Any]], task: str = "chat",
             tools: Optional[List[Dict[str, Any]]] = None) -> ChatResult:
        return self.router.chat(messages, task=task, tools=tools, options={"temperature": 0.2})


_model_manager = None


def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
