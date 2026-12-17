"""Turn an Example into token ids + labels that train only on assistant turns.

The model's own chat template is used when it supports tool calls, so the
fine-tuned model speaks the format its runtime (Ollama / llama.cpp) expects.
Templates without tool support get Hermes-style text instead
(`<tool_call>{json}</tool_call>`), which `intelligence.inference.toolcalls`
parses at runtime.

Loss masking: each assistant turn's character span is found by rendering the
conversation up to that turn (with the generation prompt) and through it; the
span is mapped to tokens with the fast tokenizer's offsets. If a template
rewrites history so prefixes do not line up, the example falls back to
"everything after the first user turn" and is counted, never silently wrong.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from model_lab.dataset.schema import Example
from model_lab.dataset.tools import schemas

IGNORE = -100


def supports_tools(tokenizer) -> bool:
    tpl = getattr(tokenizer, "chat_template", None) or ""
    return "tool_call" in tpl or "tools" in tpl


def to_text_tool_format(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fallback for templates without tools: inline schemas, calls and results as text."""
    out: List[Dict[str, Any]] = []
    tool_block = ""
    if tools:
        lines = "\n".join(json.dumps(t["function"], ensure_ascii=False) for t in tools)
        tool_block = ("\n\n# Tools\nYou may call these tools. To call one, reply with "
                      "<tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>\n" + lines)
    for i, m in enumerate(messages):
        role, content = m["role"], m.get("content") or ""
        if role == "system":
            out.append({"role": "system", "content": content + tool_block})
            tool_block = ""
        elif role == "assistant" and m.get("tool_calls"):
            calls = "\n".join("<tool_call>" + json.dumps({"name": c["function"]["name"],
                                                          "arguments": c["function"]["arguments"]},
                                                         ensure_ascii=False) + "</tool_call>"
                              for c in m["tool_calls"])
            out.append({"role": "assistant", "content": (content + "\n" if content else "") + calls})
        elif role == "tool":
            out.append({"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"})
        else:
            out.append({"role": role, "content": content})
        if i == 0 and role != "system" and tool_block:
            out.insert(0, {"role": "system", "content": tool_block.strip()})
            tool_block = ""
    return out


def _render(tokenizer, messages, tools, add_generation_prompt: bool) -> str:
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if tools:
        kwargs["tools"] = tools
    try:  # Qwen3 hybrid templates: train the non-thinking mode
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def prepare_messages(tokenizer, ex: Example) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    tools = schemas(ex.tools) if ex.tools else []
    if supports_tools(tokenizer):
        return ex.messages, tools
    return to_text_tool_format(ex.messages, tools), []


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Encoded:
    input_ids: List[int]
    labels: List[int]
    fallback_mask: bool
    truncated: bool


def encode(tokenizer, ex: Example, seq_len: int) -> Optional[Encoded]:
    messages, tools = prepare_messages(tokenizer, ex)
    full = _render(tokenizer, messages, tools, add_generation_prompt=False)
    spans: List[Tuple[int, int]] = []
    fallback = False
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        history = _render(tokenizer, messages[:k], tools, add_generation_prompt=False) if k else ""
        prompt = _render(tokenizer, messages[:k], tools, add_generation_prompt=True)
        through = _render(tokenizer, messages[:k + 1], tools, add_generation_prompt=False)
        if not full.startswith(through) or not through.startswith(history):
            fallback = True
            break
        # The generation prompt may differ from the rendered turn (e.g. an empty <think>
        # block): the answer starts where they diverge, never inside the history.
        start = _common_prefix_len(prompt, through)
        if start < len(history) or start >= len(through):
            fallback = True
            break
        spans.append((start, len(through)))
    if fallback:
        first_user = next(i for i, m in enumerate(messages) if m["role"] == "user")
        start = len(_render(tokenizer, messages[:first_user + 1], tools, add_generation_prompt=True))
        spans = [(start, len(full))]

    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [IGNORE] * len(ids)
    for t, (a, b) in enumerate(offsets):
        if b > a and any(s <= a and b <= e for s, e in spans):
            labels[t] = ids[t]
    truncated = len(ids) > seq_len
    if truncated:
        ids, labels = ids[:seq_len], labels[:seq_len]
    if all(lbl == IGNORE for lbl in labels):
        return None  # nothing to learn within the window
    return Encoded(ids, labels, fallback, truncated)
