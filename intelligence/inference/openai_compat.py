"""OpenAI-compatible local servers: llama.cpp `llama-server` (GGUF), LM Studio, vLLM, MLC.

Only for local or user-owned endpoints; JARVIS never requires a cloud API.
Example: ``llama-server -m model.gguf --port 8080 --jinja`` then
``OpenAICompatBackend("http://127.0.0.1:8080")``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional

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


class OpenAICompatBackend(InferenceBackend):
    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 300.0, name: str = "llamacpp",
                 template_kwargs: Optional[Dict[str, Any]] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("JARVIS_LOCAL_LLM_KEY")
        self.timeout = timeout
        self.name = name
        # llama-server extension: variables for the model's chat template, e.g. {"enable_thinking": False}.
        # Not sent by default because other OpenAI-compatible servers may reject unknown fields.
        self.template_kwargs = template_kwargs

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def available(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/v1/models", headers=self._headers(), timeout=3).status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> List[str]:
        try:
            resp = requests.get(f"{self.base_url}/v1/models", headers=self._headers(), timeout=5)
            resp.raise_for_status()
            return [m.get("id") for m in resp.json().get("data", []) if m.get("id")]
        except (requests.RequestException, ValueError):
            return []

    @staticmethod
    def _to_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for i, m in enumerate(messages):
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [
                    {
                        "id": tc.get("id") or f"call_{i}_{j}",
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": json.dumps(tc["function"].get("arguments", {})),
                        },
                    }
                    for j, tc in enumerate(m["tool_calls"])
                ]
            out.append(m)
        return out

    def chat(self, messages, model, tools=None, options=None, cancel: Optional[CancelToken] = None) -> ChatResult:
        options = options or {}
        payload: Dict[str, Any] = {
            "model": model,
            "messages": self._to_openai_messages(messages),
            "stream": False,
            "temperature": options.get("temperature", 0.2),
        }
        if "num_predict" in options:
            payload["max_tokens"] = options["num_predict"]
        if tools:
            payload["tools"] = tools
        if self.template_kwargs:
            payload["chat_template_kwargs"] = {**self.template_kwargs, **(
                {"enable_thinking": options["think"]} if options.get("think") is not None else {})}
        if cancel is not None:
            cancel.raise_if_cancelled()
        start = time.monotonic()
        try:
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions", json=payload, headers=self._headers(), timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            raise InferenceError(f"{self.name}: {exc}") from exc
        if cancel is not None and cancel.cancelled:
            raise InferenceCancelled("cancelled")
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        prompt_ms = (data.get("timings") or {}).get("prompt_ms")  # llama-server only
        return ChatResult(
            content=strip_thinking(msg.get("content") or ""),
            tool_calls=parse_native(msg.get("tool_calls")),
            model=model,
            backend=self.name,
            thinking=msg.get("reasoning_content") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            duration_s=time.monotonic() - start,
            finish_reason=str(choice.get("finish_reason") or ""),
            first_token_s=prompt_ms / 1000 if prompt_ms else None,
        )

    def stream(self, messages, model, options=None, cancel=None) -> Iterator[str]:
        payload = {"model": model, "messages": self._to_openai_messages(messages), "stream": True}
        if self.template_kwargs:
            payload["chat_template_kwargs"] = self.template_kwargs
        try:
            with requests.post(
                f"{self.base_url}/v1/chat/completions", json=payload, headers=self._headers(), stream=True,
                timeout=self.timeout,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel is not None and cancel.cancelled:
                        raise InferenceCancelled("cancelled")
                    if not line or not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        break
                    delta = (json.loads(body).get("choices") or [{}])[0].get("delta") or {}
                    if delta.get("content"):
                        yield delta["content"]
        except InferenceError:
            raise
        except (requests.RequestException, ValueError) as exc:
            raise InferenceError(f"{self.name}: {exc}") from exc

    def embed(self, texts: List[str], model: str) -> List[List[float]]:
        try:
            resp = requests.post(
                f"{self.base_url}/v1/embeddings", json={"model": model, "input": texts}, headers=self._headers(),
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise InferenceError(f"{self.name} embed: {exc}") from exc
