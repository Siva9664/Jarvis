"""Ollama backend (local GGUF models via the Ollama daemon)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

import requests

from intelligence.inference.base import (
    CancelToken,
    ChatResult,
    InferenceBackend,
    InferenceCancelled,
    InferenceError,
    strip_thinking,
)
from intelligence.inference.toolcalls import parse_native

DEFAULT_URL = "http://localhost:11434"

NO_THOUGHT = {"role": "assistant", "content": "", "thinking": "\n\n"}
CODE_START = "```python\n"


def _billions(size: Any) -> Optional[float]:
    """"4.0B" -> 4.0, "751.63M" -> 0.75"""
    try:
        return round(float(str(size)[:-1]) * {"B": 1, "M": 0.001, "K": 1e-6}[str(size)[-1]], 3)
    except (ValueError, KeyError, IndexError):
        return None


class OllamaBackend(InferenceBackend):
    name = "ollama"

    def __init__(self, base_url: Optional[str] = None, timeout: float = 300.0, think: Optional[bool] = False):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_URL)).rstrip("/")
        self.timeout = timeout
        # Assistant replies default to no visible reasoning: lower latency on CPUs/phones.
        self.think = think
        self._abilities: Dict[str, Dict[str, bool]] = {}

    def available(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/api/version", timeout=3).status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> List[str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            return [m.get("name") for m in resp.json().get("models", []) if m.get("name")]
        except (requests.RequestException, ValueError):
            return []

    def loaded_models(self) -> Optional[List[str]]:
        try:
            resp = requests.get(f"{self.base_url}/api/ps", timeout=3)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models") or [] if m.get("name")]
        except (requests.RequestException, ValueError, AttributeError, TypeError):
            return None

    def version(self) -> Optional[str]:
        try:
            return str(requests.get(f"{self.base_url}/api/version", timeout=3).json()["version"])
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None

    def details(self) -> Dict[str, Dict[str, Any]]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            return {m["name"]: {"fingerprint": m.get("digest"), "bytes": m.get("size"),
                                "params_b": _billions((m.get("details") or {}).get("parameter_size"))}
                    for m in resp.json().get("models") or [] if m.get("name")}
        except (requests.RequestException, ValueError, AttributeError, TypeError):
            return {}

    def memory_mb(self, model: str) -> Optional[int]:
        try:
            for m in requests.get(f"{self.base_url}/api/ps", timeout=3).json().get("models") or []:
                if m.get("name") == model and m.get("size"):
                    return int(m["size"] / 2**20)
        except (requests.RequestException, ValueError, AttributeError, TypeError):
            pass
        return None

    def pull(self, model: str, progress: Callable[[int, int], None], cancel: Optional[CancelToken] = None) -> None:
        """Download a model from Ollama's library. A download that was cut off continues where it stopped."""
        done: Dict[str, int] = {}
        total: Dict[str, int] = {}
        try:
            with requests.post(f"{self.base_url}/api/pull", json={"model": model, "stream": True}, stream=True,
                               timeout=(10, 120)) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel is not None and cancel.cancelled:
                        raise InferenceCancelled("cancelled")
                    said = json.loads(line) if line else {}
                    if said.get("error"):
                        raise InferenceError(str(said["error"]))
                    if said.get("digest") and said.get("total"):
                        total[said["digest"]] = int(said["total"])
                        done[said["digest"]] = int(said.get("completed") or 0)
                        progress(sum(done.values()), sum(total.values()))
                    if said.get("status") == "success":
                        return
        except (requests.RequestException, ValueError) as exc:
            raise InferenceError(f"the download from Ollama stopped: {exc}") from exc
        raise InferenceError("the download from Ollama ended early; start it again to continue")

    def model_info(self, model: str) -> Dict[str, Any]:
        """Size on disk and details, from /api/tags (no model load)."""
        try:
            for m in requests.get(f"{self.base_url}/api/tags", timeout=5).json().get("models", []):
                if m.get("name") == model:
                    return m
        except (requests.RequestException, ValueError):
            pass
        return {}

    def thinking_only(self, model: str) -> bool:
        """True for models that always reason (e.g. Qwen3-*-Thinking-2507).

        Such models ignore ``think: false`` and write their reasoning into the
        answer. Their template has no branch for thinking switched off (hybrid
        templates test ``not $.Think``), so we detect them from /api/show and
        request ``think: true`` instead: the reasoning then arrives in the
        separate ``thinking`` field and the answer stays clean.
        """
        return self._thinking(model).get("only", False)

    def _thinking(self, model: str) -> Dict[str, bool]:
        """{"can": it can reason, "only": it cannot be switched off}, or {} while Ollama does not say."""
        if model not in self._abilities:
            try:
                info = requests.post(f"{self.base_url}/api/show", json={"model": model}, timeout=5).json()
                template = info.get("template") or ""
                # Ollama also says "thinking" for an instruct model whose template only knows how to leave thoughts
                # out. The model file itself says what it was trained for.
                kind = str((info.get("model_info") or {}).get("general.finetune") or "").lower()
                can = "thinking" in (info.get("capabilities") or []) and kind != "instruct"
                self._abilities[model] = {"can": can, "only": can and "not $.Think" not in template}
            except (requests.RequestException, ValueError):
                return {}  # do not cache, try again next time
        return self._abilities[model]

    def _payload(self, messages, model, tools, options, stream) -> Dict[str, Any]:
        options = dict(options or {})
        # These three are for this request only; they are not options of Ollama's own.
        asked = options.pop("think", None)
        quick, thinking_tokens = options.pop("quick_tokens", None), options.pop("thinking_tokens", None)
        payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": stream, "options": options}
        if tools:
            payload["tools"] = tools
        if asked is True:
            if self._thinking(model).get("can"):  # Ollama refuses the request for a model that cannot
                payload["think"] = True
        elif asked is False and self.thinking_only(model):
            # It always starts with a thought, so it gets one that is already over. Ollama lets a model continue a
            # last message of the assistant.
            payload["think"] = True
            payload["messages"] = [*messages, NO_THOUGHT]
        elif asked is False:
            payload["think"] = False
        elif self.think is not None:
            payload["think"] = True if (self.think is False and self.thinking_only(model)) else self.think
        if quick and asked is None and self.thinking_only(model):
            # Only with the code block already open does such a model go straight to the code.
            payload["messages"] = [*messages, {**NO_THOUGHT, "content": CODE_START}]
            options["num_predict"] = quick
        elif thinking_tokens and payload.get("think") and asked is not False:
            options["num_predict"] = thinking_tokens  # the thoughts count as well
        return payload

    def chat(self, messages, model, tools=None, options=None, cancel: Optional[CancelToken] = None) -> ChatResult:
        # Stream internally so cancellation takes effect between chunks.
        content, thinking, tool_calls = [], [], []
        final: Dict[str, Any] = {}
        start = time.monotonic()
        payload = self._payload(messages, model, tools, options, True)
        if payload["messages"] and payload["messages"][-1].get("content") == CODE_START:
            content.append(CODE_START)  # Ollama returns only what the model added
        for chunk in self._iter_chunks(payload, cancel):
            msg = chunk.get("message") or {}
            content.append(msg.get("content") or "")
            thinking.append(msg.get("thinking") or "")
            tool_calls.extend(msg.get("tool_calls") or [])
            if chunk.get("done"):
                final = chunk
        prompt_ns = final.get("prompt_eval_duration")
        duration = (final.get("eval_duration") or 0) / 1e9 or (time.monotonic() - start)
        return ChatResult(
            content=strip_thinking("".join(content)),
            tool_calls=parse_native(tool_calls),
            model=model,
            backend=self.name,
            thinking="".join(thinking),
            prompt_tokens=int(final.get("prompt_eval_count") or 0),
            completion_tokens=int(final.get("eval_count") or 0),
            duration_s=float(duration),
            finish_reason=str(final.get("done_reason") or ""),
            first_token_s=prompt_ns / 1e9 if prompt_ns else None,
        )

    def stream(self, messages, model, options=None, cancel=None) -> Iterator[str]:
        for chunk in self._iter_chunks(self._payload(messages, model, None, options, True), cancel):
            text = (chunk.get("message") or {}).get("content")
            if text:
                yield text

    def _iter_chunks(self, payload: Dict[str, Any], cancel: Optional[CancelToken]) -> Iterator[Dict[str, Any]]:
        try:
            with requests.post(f"{self.base_url}/api/chat", json=payload, stream=True, timeout=self.timeout) as resp:
                if resp.status_code == 404:
                    raise InferenceError(f"model '{payload['model']}' not found in Ollama")
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel is not None and cancel.cancelled:
                        raise InferenceCancelled("cancelled")
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise InferenceError(str(chunk["error"]))
                    yield chunk
        except InferenceError:
            raise
        except (requests.RequestException, ValueError) as exc:
            raise InferenceError(f"ollama: {exc}") from exc

    def embed(self, texts: List[str], model: str) -> List[List[float]]:
        try:
            resp = requests.post(
                f"{self.base_url}/api/embed", json={"model": model, "input": texts, "truncate": True}, timeout=self.timeout
            )
            resp.raise_for_status()
            embeddings = resp.json().get("embeddings")
        except (requests.RequestException, ValueError) as exc:
            raise InferenceError(f"ollama embed: {exc}") from exc
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise InferenceError("ollama embed: unexpected response")
        return embeddings

    def unload(self, model: str) -> None:
        try:
            requests.post(f"{self.base_url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=10)
        except requests.RequestException:
            pass
