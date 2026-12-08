"""
Local AI Model Manager for Ollama integration.
Discovers local models, tests availability, handles streaming, and dynamic fallbacks.
"""

from typing import Any, Dict, List, Optional

import requests

from backend.app.core.config import get_config


class ModelManager:
    def __init__(self):
        self.config = get_config()

    def get_ollama_status(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.config.ollama_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name") for m in data.get("models", [])]
                return {
                    "online": True,
                    "url": self.config.ollama_url,
                    "active_model": self.config.default_model,
                    "available_models": models,
                }
        except Exception as e:
            return {
                "online": False,
                "url": self.config.ollama_url,
                "error": str(e),
                "active_model": self.config.default_model,
                "available_models": [],
            }
        return {"online": False, "available_models": []}

    def list_models(self) -> List[str]:
        status = self.get_ollama_status()
        return status.get("available_models", [])

    def chat_complete(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        target_model = model or self.config.default_model
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = tools

        try:
            resp = requests.post(f"{self.config.ollama_url}/api/chat", json=payload, timeout=self.config.timeout_seconds)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            # Fallback to secondary model if configured
            if target_model != self.config.reasoning_model:
                try:
                    payload["model"] = self.config.reasoning_model
                    resp = requests.post(f"{self.config.ollama_url}/api/chat", json=payload, timeout=self.config.timeout_seconds)
                    return resp.json()
                except Exception:
                    pass
            return {"error": str(e), "message": {"role": "assistant", "content": f"Ollama Error: {str(e)}"}}

_model_manager = None

def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
