"""
Local-first LLM Client for Ollama / OpenAI-compatible APIs.
Supports chat completions, streaming, and native tool-calling JSON schemas.
"""

import json
from typing import Any, Dict, Generator, List, Optional
import requests
from jarvis.config.settings import get_settings

class OllamaClient:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.default_model
        self.timeout = 180

    def is_available(self) -> bool:
        """Checks if the local Ollama instance is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def list_local_models(self) -> List[str]:
        """Lists all installed models in Ollama."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                return [m.get("name") for m in data.get("models", [])]
        except Exception:
            pass
        return []

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Sends a chat request to Ollama.
        If tools are provided, stream is forced to False so that tool_calls can be parsed cleanly.
        """
        settings = get_settings()
        url = f"{self.base_url}/api/chat"

        # If tools are present, disable streaming to ensure atomic tool_call payload
        should_stream = stream and (not tools)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": should_stream,
            "options": {
                "temperature": temperature if temperature is not None else settings.temperature,
            },
        }

        if tools:
            payload["tools"] = tools

        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.ConnectionError:
            return {
                "message": {
                    "role": "assistant",
                    "content": f"Error: Cannot connect to Ollama at {self.base_url}. Make sure 'ollama serve' is running.",
                }
            }
        except Exception as e:
            return {
                "message": {
                    "role": "assistant",
                    "content": f"Ollama Error: {str(e)}",
                }
            }

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
    ) -> Generator[str, None, None]:
        """Streams text chunks from Ollama for fluid conversation."""
        settings = get_settings()
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature if temperature is not None else settings.temperature,
            },
        }

        try:
            resp = requests.post(url, json=payload, stream=True, timeout=self.timeout)
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    msg = data.get("message", {})
                    content = msg.get("content", "")
                    if content:
                        yield content
        except Exception as e:
            yield f"\n[Stream Error: {str(e)}]"
