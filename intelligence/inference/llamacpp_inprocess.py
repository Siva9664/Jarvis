"""In-process GGUF inference with llama-cpp-python (no server, works offline).

This is the backend for devices that cannot or should not run Ollama: the
Android app (via Chaquopy / Termux), the desktop app's bundled runtime, and
any machine where the owner only copied a `.gguf` file. Models are GGUF
paths, usually exported by `model_lab.export` and listed in the registry.

The package is optional; `available()` is False when it is not installed.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from intelligence.inference.base import (
    CancelToken,
    ChatResult,
    InferenceBackend,
    InferenceCancelled,
    InferenceError,
    strip_thinking,
)
from intelligence.inference.toolcalls import parse_native, parse_text


class LlamaCppInProcessBackend(InferenceBackend):
    name = "gguf"

    def __init__(self, model_dir: Optional[Path] = None, n_ctx: int = 4096, n_threads: Optional[int] = None):
        self.model_dir = Path(model_dir) if model_dir else None
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self._models: Dict[str, Any] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _lib():
        try:
            import llama_cpp  # type: ignore[import-not-found]
        except ImportError:
            return None
        return llama_cpp

    def available(self) -> bool:
        return self._lib() is not None

    def list_models(self) -> List[str]:
        if not self.model_dir or not self.model_dir.is_dir():
            return []
        return sorted(str(p) for p in self.model_dir.rglob("*.gguf"))

    def details(self) -> Dict[str, Dict[str, Any]]:
        from intelligence.inference.llamaserver import gguf_details

        return gguf_details(self.list_models())

    def _load(self, model: str):
        lib = self._lib()
        if lib is None:
            raise InferenceError("llama-cpp-python is not installed")
        path = Path(model)
        if not path.is_file() and self.model_dir:
            path = self.model_dir / model
        if not path.is_file():
            raise InferenceError(f"GGUF model not found: {model}")
        with self._lock:
            if model not in self._models:
                self._models[model] = lib.Llama(model_path=str(path), n_ctx=self.n_ctx, n_threads=self.n_threads,
                                                verbose=False)
            return self._models[model]

    def chat(self, messages, model, tools=None, options=None, cancel: Optional[CancelToken] = None) -> ChatResult:
        llm = self._load(model)
        opts = options or {}
        start = time.monotonic()
        content, raw_calls, finish = [], [], ""
        completion_tokens = 0
        for chunk in llm.create_chat_completion(messages=messages, tools=tools or None, stream=True,
                                                temperature=opts.get("temperature", 0.7),
                                                max_tokens=opts.get("num_predict", 1024)):
            if cancel is not None and cancel.cancelled:
                raise InferenceCancelled("cancelled")
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
                completion_tokens += 1
            raw_calls.extend(delta.get("tool_calls") or [])
            finish = choice.get("finish_reason") or finish
        text = strip_thinking("".join(content))
        calls = parse_native(raw_calls)
        if not calls and tools:
            calls, text = parse_text(text, {t["function"]["name"] for t in tools})
        return ChatResult(content=text, tool_calls=calls, model=model, backend=self.name,
                          completion_tokens=completion_tokens, duration_s=time.monotonic() - start,
                          finish_reason=finish)

    def stream(self, messages, model, options=None, cancel=None) -> Iterator[str]:
        llm = self._load(model)
        opts = options or {}
        for chunk in llm.create_chat_completion(messages=messages, stream=True,
                                                temperature=opts.get("temperature", 0.7),
                                                max_tokens=opts.get("num_predict", 1024)):
            if cancel is not None and cancel.cancelled:
                raise InferenceCancelled("cancelled")
            text = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if text:
                yield text

    def unload(self, model: str) -> None:
        with self._lock:
            self._models.pop(model, None)
