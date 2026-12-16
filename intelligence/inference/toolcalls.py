"""Tool-call normalisation and argument validation.

Small models often lack native tool calling or emit malformed calls. This
module (1) extracts calls written as text (``<tool_call>{...}</tool_call>`` or
a JSON object with "name"/"arguments") and (2) validates arguments against the
tool's JSON schema before anything executes. Invalid calls are rejected, never
"repaired" into something the model did not ask for.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from intelligence.inference.base import ToolCall

_TAGGED = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _coerce_args(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    if raw is None:
        return {}
    return None


def parse_native(tool_calls: Any) -> List[ToolCall]:
    """Normalise Ollama/OpenAI tool_calls lists. Calls with unparseable args are dropped."""
    out: List[ToolCall] = []
    for tc in tool_calls or []:
        fn = (tc or {}).get("function") or {}
        name = fn.get("name")
        args = _coerce_args(fn.get("arguments"))
        if name and args is not None:
            out.append(ToolCall(name=str(name), arguments=args, id=tc.get("id")))
    return out


def parse_text(content: str, known_tools: Optional[set] = None) -> Tuple[List[ToolCall], str]:
    """Extract text-encoded tool calls. Returns (calls, content without the call markup)."""
    calls: List[ToolCall] = []
    remaining = content or ""
    for pattern in (_TAGGED, _FENCED):
        for match in pattern.finditer(remaining):
            try:
                obj = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            name = obj.get("name") if isinstance(obj, dict) else None
            args = _coerce_args(obj.get("arguments", obj.get("parameters"))) if isinstance(obj, dict) else None
            if not name or args is None:
                continue
            if known_tools is not None and name not in known_tools:
                continue
            calls.append(ToolCall(name=name, arguments=args))
        if calls:
            remaining = pattern.sub("", remaining)
            break
    return calls, remaining.strip()


def validate_arguments(schema: Dict[str, Any], arguments: Dict[str, Any]) -> Optional[str]:
    """Validate against a tool's JSON schema (the subset our tools use).

    Accepts either a full tool schema ({"function": {"parameters": ...}}) or the
    parameters object itself. Returns an error string, or None when valid.
    """
    params = schema.get("function", {}).get("parameters", schema) if "function" in schema else schema
    if not isinstance(arguments, dict):
        return "arguments must be an object"
    props: Dict[str, Any] = params.get("properties", {}) or {}
    for req in params.get("required", []) or []:
        if req not in arguments or arguments[req] is None:
            return f"missing required argument '{req}'"
    for key, value in arguments.items():
        if key not in props:
            if params.get("additionalProperties") is False:
                return f"unexpected argument '{key}'"
            continue
        expected = props[key].get("type")
        py_type = _JSON_TYPES.get(expected)
        if py_type is None or value is None:
            continue
        if expected in ("integer", "number") and isinstance(value, bool):
            return f"argument '{key}' must be {expected}"
        if not isinstance(value, py_type):
            return f"argument '{key}' must be {expected}"
        enum = props[key].get("enum")
        if enum and value not in enum:
            return f"argument '{key}' must be one of {enum}"
    return None
