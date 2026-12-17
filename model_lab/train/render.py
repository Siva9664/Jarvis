"""Turn an Example into token ids + labels that train only on assistant turns.

The model's own chat template is used when it supports tool calls, so the
fine-tuned model speaks the format its runtime (Ollama / llama.cpp) expects.
Templates without tool support get Hermes-style text instead
(`<tool_call>{json}</tool_call>`), which `intelligence.inference.toolcalls`
parses at runtime.

Loss masking: each assistant turn's character span is found by rendering the
conversation up to that turn (with the generation prompt) and through it. Templates
that render a turn differently once later turns follow (Qwen3 drops the empty
think block from earlier turns) are instead masked from the assistant header to
the end-of-turn marker, and the count of turns must match. An empty
`<think></think>` block is never trained. Spans are mapped to tokens with the
fast tokenizer's offsets. An example that cannot be masked exactly is skipped,
never trained with a guessed mask.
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
    marker_mask: bool  # True = spans found from turn markers (template is not prefix-stable)
    truncated: bool


# (assistant turn header, end-of-turn marker) per template family.
TURN_MARKERS = [
    ("<|im_start|>assistant\n", "<|im_end|>"),  # ChatML: Qwen, SmolLM
    ("<start_of_turn>model\n", "<end_of_turn>"),  # Gemma
    ("<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>"),  # Llama 3
]
_EMPTY_THINK = ("<think>\n\n</think>\n\n", "<think>\n</think>\n\n", "<think></think>")


def _prefix_spans(tokenizer, messages, tools, full: str) -> Optional[List[Tuple[int, int]]]:
    """Spans by rendering up to / through each assistant turn. Fails on templates that
    render a turn differently when it is the last message (e.g. Qwen3's empty think block)."""
    spans: List[Tuple[int, int]] = []
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        history = _render(tokenizer, messages[:k], tools, add_generation_prompt=False) if k else ""
        prompt = _render(tokenizer, messages[:k], tools, add_generation_prompt=True)
        through = _render(tokenizer, messages[:k + 1], tools, add_generation_prompt=False)
        if not full.startswith(through) or not through.startswith(history):
            return None
        start = _common_prefix_len(prompt, through)
        if start < len(history) or start >= len(through):
            return None
        spans.append((start, len(through)))
    return spans


def _marker_spans(full: str, n_assistant: int) -> Optional[List[Tuple[int, int]]]:
    """Spans from the template's assistant header to its end-of-turn marker (inclusive)."""
    for header, end in TURN_MARKERS:
        spans: List[Tuple[int, int]] = []
        pos = 0
        while True:
            i = full.find(header, pos)
            if i < 0:
                break
            start = i + len(header)
            j = full.find(end, start)
            if j < 0:
                return None
            spans.append((start, j + len(end)))
            pos = j + len(end)
        if spans:
            return spans if len(spans) == n_assistant else None
    return None


def _strip_empty_think(full: str, spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out = []
    for a, b in spans:
        for think in _EMPTY_THINK:
            if full.startswith(think, a):
                a += len(think)
                break
        out.append((a, b))
    return out


def encode(tokenizer, ex: Example, seq_len: int) -> Optional[Encoded]:
    """Token ids + labels with loss only on assistant turns. None if the example cannot be
    masked exactly (it is skipped, never trained with a guessed mask) or has nothing to learn."""
    messages, tools = prepare_messages(tokenizer, ex)
    full = _render(tokenizer, messages, tools, add_generation_prompt=False)
    n_assistant = sum(1 for m in messages if m["role"] == "assistant")
    spans = _prefix_spans(tokenizer, messages, tools, full)
    used_markers = spans is None
    if spans is None:
        spans = _marker_spans(full, n_assistant)
    if spans is None:
        return None
    spans = _strip_empty_think(full, spans)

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
        return None
    return Encoded(ids, labels, used_markers, truncated)
