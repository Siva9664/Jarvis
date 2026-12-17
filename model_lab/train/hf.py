"""Transformers generator (base model + optional LoRA adapter) for the eval harness."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from model_lab.train.render import _render, supports_tools, to_text_tool_format


def load(model_path: str, adapter: Optional[str] = None, dtype: str = "float32"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter or model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def hf_generator(model_path: str, adapter: Optional[str] = None, max_new_tokens: int = 256):
    import torch

    from intelligence.inference.toolcalls import parse_text

    tokenizer, model = load(model_path, adapter)
    native = supports_tools(tokenizer)

    def gen(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]):
        msgs, tls = (messages, tools) if native else (to_text_tool_format(messages, tools), [])
        prompt = _render(tokenizer, msgs, tls, add_generation_prompt=True)
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:]
        text = tokenizer.decode(new, skip_special_tokens=True)
        from intelligence.inference.base import strip_thinking

        text = strip_thinking(text)
        known = {t["function"]["name"] for t in tools}
        calls, rest = parse_text(text, known_tools=known or None)
        return rest.strip(), [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls], len(new)

    return gen
