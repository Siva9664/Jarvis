"""Task-aware routing with graceful fallback across backends and models.

A route is an ordered list of (backend, model) targets per task type
("chat", "reasoning", "tools", "embed"). The router skips backends that are
down and models that are not installed, falls through on errors, and never
retries after the caller cancels.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

from intelligence.inference.base import CancelToken, ChatResult, InferenceBackend, InferenceCancelled, InferenceError
from intelligence.inference.toolcalls import parse_text

logger = logging.getLogger(__name__)

HEALTH_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class ModelTarget:
    backend: str
    model: str

    def __str__(self) -> str:
        return f"{self.backend}:{self.model}"


class NoModelAvailable(InferenceError):
    pass


class InferenceRouter:
    def __init__(self, backends: Dict[str, InferenceBackend], routes: Dict[str, List[ModelTarget]]):
        self.backends = backends
        self.routes = {task: list(targets) for task, targets in routes.items()}
        self._health: Dict[str, Tuple[float, bool, List[str]]] = {}
        self._lock = threading.Lock()
        self.last_target: Optional[ModelTarget] = None
        self.measured: Dict[str, Dict[str, float]] = {}  # target -> tokens_per_second (moving average), used_at

    # --- health -------------------------------------------------------------
    def _backend_state(self, name: str) -> Tuple[bool, List[str]]:
        now = time.monotonic()
        with self._lock:
            cached = self._health.get(name)
            if cached and now - cached[0] < HEALTH_TTL_SECONDS:
                return cached[1], cached[2]
        backend = self.backends.get(name)
        up = bool(backend and backend.available())
        models = backend.list_models() if up else []
        with self._lock:
            self._health[name] = (now, up, models)
        return up, models

    def invalidate(self, backend: Optional[str] = None) -> None:
        with self._lock:
            if backend:
                self._health.pop(backend, None)
            else:
                self._health.clear()

    def candidates(self, task: str) -> List[ModelTarget]:
        # An empty route is an answer: no model may do this. Only a task without a route is treated as chat.
        targets = self.routes[task] if task in self.routes else self.routes.get("chat", [])
        usable = []
        for t in targets:
            up, models = self._backend_state(t.backend)
            if up and (not models or t.model in models):
                usable.append(t)
        return usable

    def set_route(self, task: str, targets: List[ModelTarget]) -> None:
        """Dynamic model switching: replace a task's ordered targets."""
        self.routes[task] = list(targets)

    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"backends": {}, "routes": {}}
        for name in self.backends:
            up, models = self._backend_state(name)
            out["backends"][name] = {"online": up, "models": models}
        for task, targets in self.routes.items():
            out["routes"][task] = [str(t) for t in targets]
        return out

    # --- inference ----------------------------------------------------------
    def chat(
        self,
        messages: List[Dict[str, Any]],
        task: str = "chat",
        tools: Optional[List[Dict[str, Any]]] = None,
        options: Optional[Dict[str, Any]] = None,
        cancel: Optional[CancelToken] = None,
        only: Optional[str] = None,
    ) -> ChatResult:
        """`only` ("backend:model") asks one model of the "any" route, which was chosen for this request."""
        if only is not None and "any" in self.routes:
            task = "any"
        errors = []
        known = {t["function"]["name"] for t in tools or [] if "function" in t}
        for target in self.candidates(task):
            if only is not None and str(target) != only:
                continue
            if cancel is not None:
                cancel.raise_if_cancelled()
            try:
                result = self.backends[target.backend].chat(messages, target.model, tools, options, cancel)
            except InferenceCancelled:
                raise
            except InferenceError as exc:
                logger.warning("inference target %s failed: %s", target, exc)
                errors.append(f"{target}: {exc}")
                self.invalidate(target.backend)
                continue
            if tools and not result.tool_calls:
                # Models without native tool calling may write the call as text.
                calls, rest = parse_text(result.content, known)
                if calls:
                    result.tool_calls, result.content = calls, rest
            self.last_target = target
            self._measure(target, result)
            return result
        raise NoModelAvailable("no model available for task '%s'%s" % (task, f" ({'; '.join(errors)})" if errors else ""))

    def _measure(self, target: ModelTarget, result: ChatResult) -> None:
        speed = result.tokens_per_second if result.completion_tokens >= 8 else 0.0  # shorter answers say little
        with self._lock:
            known = self.measured.setdefault(str(target), {})
            known["used_at"] = time.time()
            if speed:
                known["tokens_per_second"] = round(0.7 * known.get("tokens_per_second", speed) + 0.3 * speed, 2)

    def stream(self, messages, task="chat", options=None, cancel=None) -> Iterator[str]:
        errors = []
        for target in self.candidates(task):
            started = False
            try:
                for piece in self.backends[target.backend].stream(messages, target.model, options, cancel):
                    started = True
                    yield piece
                self.last_target = target
                return
            except InferenceCancelled:
                raise
            except InferenceError as exc:
                if started:  # cannot transparently switch models mid-answer
                    raise
                errors.append(f"{target}: {exc}")
                self.invalidate(target.backend)
        raise NoModelAvailable(f"no model available for task '{task}' ({'; '.join(errors)})")

    def embed(self, texts: List[str]) -> Tuple[List[List[float]], ModelTarget]:
        for target in self.candidates("embed"):
            try:
                return self.backends[target.backend].embed(texts, target.model), target
            except InferenceError as exc:
                logger.warning("embedding target %s failed: %s", target, exc)
        raise NoModelAvailable("no embedding model available")


def _targets(backend: str, raw: str) -> List[ModelTarget]:
    return [ModelTarget(backend, m.strip()) for m in raw.split(",") if m.strip()]


def build_default_router(
    ollama_url: Optional[str] = None,
    chat_models: Optional[List[str]] = None,
    reasoning_models: Optional[List[str]] = None,
) -> InferenceRouter:
    """Router from env, with sensible local defaults. No cloud endpoints.

    JARVIS_MODEL / JARVIS_FALLBACK_MODELS   chat route (Ollama)
    JARVIS_REASONING_MODEL                 reasoning route, falls back to chat
    JARVIS_EMBED_MODEL                     embedding model (default qwen3-embedding:0.6b)
    JARVIS_LLAMACPP_URL                    optional llama-server; its models are appended as fallbacks
    """
    from intelligence.inference.ollama import OllamaBackend
    from intelligence.inference.openai_compat import OpenAICompatBackend

    backends: Dict[str, InferenceBackend] = {"ollama": OllamaBackend(ollama_url)}
    chat = [ModelTarget("ollama", m) for m in chat_models] if chat_models else (
        _targets("ollama", os.getenv("JARVIS_MODEL", "qwen3:4b"))
        + _targets("ollama", os.getenv("JARVIS_FALLBACK_MODELS", "qwen3.5:2b,qwen3.5:0.8b"))
    )
    reasoning = [ModelTarget("ollama", m) for m in reasoning_models] if reasoning_models else _targets(
        "ollama", os.getenv("JARVIS_REASONING_MODEL", "")
    )
    llama_url = os.getenv("JARVIS_LLAMACPP_URL")
    if llama_url:
        backends["llamacpp"] = OpenAICompatBackend(llama_url)
        chat += _targets("llamacpp", os.getenv("JARVIS_LLAMACPP_MODEL", "default"))
    routes = {
        "chat": chat,
        "tools": chat,
        "reasoning": reasoning + chat,
        "embed": _targets("ollama", os.getenv("JARVIS_EMBED_MODEL", "qwen3-embedding:0.6b")),
    }
    return InferenceRouter(backends, routes)
