"""In-process Hugging Face Transformers backend (optional, for model_lab evaluation
and machines without Ollama). Heavy imports happen only when used.

Install with ``pip install -e .[train]``. Not used on phones.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from intelligence.inference.base import CancelToken, ChatResult, InferenceBackend, InferenceError, strip_thinking
from intelligence.inference.toolcalls import parse_text


class TransformersBackend(InferenceBackend):
    name = "transformers"

    def __init__(self, models: Dict[str, str], adapter_paths: Optional[Dict[str, str]] = None, device: str = "auto"):
        """`models` maps a JARVIS model name to a HF repo id or local path; adapters are optional LoRA dirs."""
        self.models = models
        self.adapter_paths = adapter_paths or {}
        self.device = device
        self._loaded: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def list_models(self) -> List[str]:
        return list(self.models)

    def _load(self, model: str):
        with self._lock:
            if model in self._loaded:
                return self._loaded[model]
            if model not in self.models:
                raise InferenceError(f"transformers: unknown model '{model}'")
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise InferenceError("transformers backend needs the 'train' extra") from exc
            src = self.models[model]
            tok = AutoTokenizer.from_pretrained(src)
            lm = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32)
            if model in self.adapter_paths:
                from peft import PeftModel

                lm = PeftModel.from_pretrained(lm, self.adapter_paths[model])
            lm.eval()
            self._loaded[model] = (tok, lm)
            return tok, lm

    def chat(self, messages, model, tools=None, options=None, cancel: Optional[CancelToken] = None) -> ChatResult:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok, lm = self._load(model)
        options = options or {}

        class _Cancel(StoppingCriteria):
            def __call__(self, *args, **kwargs):
                return bool(cancel and cancel.cancelled)

        kwargs = {"tools": tools} if tools else {}
        try:
            prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
        except Exception:  # template without tool support
            prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = tok(prompt, return_tensors="pt")
        start = time.monotonic()
        with torch.no_grad():
            out = lm.generate(
                **inputs,
                max_new_tokens=int(options.get("num_predict", 256)),
                do_sample=float(options.get("temperature", 0.0)) > 0,
                temperature=max(float(options.get("temperature", 0.0)), 1e-5),
                stopping_criteria=StoppingCriteriaList([_Cancel()]),
            )
        if cancel is not None:
            cancel.raise_if_cancelled()
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        text = strip_thinking(tok.decode(new_tokens, skip_special_tokens=True))
        calls, text = parse_text(text) if tools else ([], text)
        return ChatResult(
            content=text, tool_calls=calls, model=model, backend=self.name,
            prompt_tokens=int(inputs["input_ids"].shape[1]), completion_tokens=int(len(new_tokens)),
            duration_s=time.monotonic() - start,
        )

    def unload(self, model: str) -> None:
        with self._lock:
            self._loaded.pop(model, None)
