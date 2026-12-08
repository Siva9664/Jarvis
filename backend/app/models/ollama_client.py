"""
Local-first LLM client for Ollama.
Supports chat completions, streaming, and native tool-calling JSON schemas.

Deliberately free of backend config imports so that agents and the dev CLI can
use it without the hub's secrets being present. Defaults come from env.
"""

import json
import os
from typing import Any, Dict, Generator, List, Optional

import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:4b"
DEFAULT_TEMPERATURE = 0.2


class OllamaClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        timeout: int = 180,
    ):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)).rstrip("/")
        self.model = model or os.getenv("JARVIS_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.timeout = timeout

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
        url = f"{self.base_url}/api/chat"

        # If tools are present, disable streaming to ensure atomic tool_call payload
        should_stream = stream and (not tools)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": should_stream,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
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
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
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
