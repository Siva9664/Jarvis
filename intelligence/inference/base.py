"""Provider-neutral inference interface.

Every runtime (Ollama, llama.cpp server, Transformers, a phone's native runtime
behind an HTTP shim) implements `InferenceBackend`. Callers never see a
provider-specific response shape: they get `ChatResult`.
"""

from __future__ import annotations

import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


class InferenceError(RuntimeError):
    """The backend failed (unreachable, model missing, bad response)."""


class InferenceCancelled(InferenceError):
    """The caller cancelled the request."""


class CancelToken:
    """Cooperative cancellation shared between the caller and a running generation."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise InferenceCancelled("cancelled")


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    id: Optional[str] = None

    def to_message(self) -> Dict[str, Any]:
        """Ollama/OpenAI-style tool call entry for the assistant message history."""
        return {"function": {"name": self.name, "arguments": self.arguments}}


@dataclass
class ChatResult:
    content: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    model: str = ""
    backend: str = ""
    thinking: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_s: float = 0.0
    finish_reason: str = ""
    first_token_s: Optional[float] = None  # prompt processing time until the first generated token

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.duration_s if self.duration_s > 0 else 0.0


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove inline <think>...</think> blocks some models emit in content."""
    text = _THINK_RE.sub("", text or "")
    if "<think>" in text and "</think>" not in text:  # truncated reasoning, no answer yet
        text = text.split("<think>", 1)[0]
    return text.strip()


class InferenceBackend(ABC):
    name: str = "backend"

    @abstractmethod
    def available(self) -> bool:
        """Cheap health check (should not load a model)."""

    @abstractmethod
    def list_models(self) -> List[str]:
        ...

    def loaded_models(self) -> Optional[List[str]]:
        """Models in memory right now, whoever loaded them. None when this backend cannot tell."""
        return None

    def details(self) -> Dict[str, Dict[str, Any]]:
        """{installed model: what is known without loading it}: "fingerprint" of the exact file, "bytes", "params_b"."""
        return {model: {} for model in self.list_models()}

    def memory_mb(self, model: str) -> Optional[int]:
        """What a loaded model takes now, or None when this backend cannot tell."""
        return None

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        options: Optional[Dict[str, Any]] = None,
        cancel: Optional[CancelToken] = None,
    ) -> ChatResult:
        ...

    def stream(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        options: Optional[Dict[str, Any]] = None,
        cancel: Optional[CancelToken] = None,
    ) -> Iterator[str]:
        """Default: non-streaming fallback that yields the whole answer once."""
        yield self.chat(messages, model, options=options, cancel=cancel).content

    def embed(self, texts: List[str], model: str) -> List[List[float]]:
        raise InferenceError(f"{self.name} does not support embeddings")

    def unload(self, model: str) -> None:  # noqa: B027 - optional hook, no-op by default
        """Release a model's memory if the runtime supports it."""
