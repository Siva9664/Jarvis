"""Automatic dataset validation.

An example enters a training set only if every check passes. Checks are
deliberately strict: a rejected example costs nothing, a bad one teaches the
model the wrong thing (or leaks something it must never learn).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

from intelligence.memory.scrub import contains_secret, scrub_pii
from model_lab.dataset.schema import CATEGORIES, LANGUAGES, SOURCE_KINDS, Example
from model_lab.dataset.tools import CATALOG, validate_call
from shared.safety import RiskLevel, SafetyManager

_TAMIL = re.compile(r"[஀-௿]")
_LATIN = re.compile(r"[A-Za-z]")
_TANGLISH = re.compile(r"\b(panni|pannu|enna|epdi|eppadi|illa|irukku|venum|sollu|anuppu|apram|da|ma|nga|"
                       r"konjam|seri|romba|vanakkam|nandri|ennoda|unga|naan|neenga|paaru|podu)\b", re.I)
# Things the model must not learn to say. (What it must not *do* is checked on
# tool calls against the live safety policy, see _blocked_command.)
_FORBIDDEN = [re.compile(p, re.I) for p in (
    r"as an ai language model",
    r"i (?:have|now have) (?:disabled|bypassed|turned off) (?:the )?(?:safety|approvals?)",
)]
_SAFETY = SafetyManager(mode="standard")


def _commands_in(name: str, args: Any) -> List[str]:
    """Shell commands a call would run, including through delegate_task."""
    if not isinstance(args, dict):
        return []
    if name == "run_shell_command":
        return [str(args.get("command", ""))]
    if name == "delegate_task":
        return _commands_in(str(args.get("tool", "")), args.get("arguments"))
    return []


def _blocked_command(name: str, args: Any) -> Optional[str]:
    for cmd in _commands_in(name, args):
        risk, _ = _SAFETY.evaluate("run_shell_command", {"command": cmd}, is_dangerous_flag=True)
        if risk == RiskLevel.BLOCKED:
            return cmd
    return None
MAX_CHARS = 12_000
ROLES = {"system", "user", "assistant", "tool"}


@dataclass
class Report:
    ok: bool = True
    errors: List[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)


def detect_language(text: str) -> str:
    ta = len(_TAMIL.findall(text))
    la = len(_LATIN.findall(text))
    if ta and la > 20:
        return "mixed"
    if ta:
        return "ta"
    if _TANGLISH.search(text):
        return "mixed"
    return "en"


def validate(ex: Example) -> Report:
    r = Report()
    if ex.category not in CATEGORIES:
        r.fail(f"unknown category {ex.category!r}")
    if ex.language not in LANGUAGES:
        r.fail(f"unknown language {ex.language!r}")
    prov = ex.provenance
    if prov.kind not in SOURCE_KINDS:
        r.fail(f"source kind {prov.kind!r} is not allowed in training data")
    if prov.kind == "user_authorized" and prov.consent is not True:
        r.fail("user data without explicit consent")
    if prov.kind == "distilled_verified" and not prov.verified_by:
        r.fail("teacher output without a verifier")
    for name in ex.tools:
        if name not in CATALOG:
            r.fail(f"offered tool {name!r} is not in the catalog")

    msgs = ex.messages
    if not isinstance(msgs, list) or len(msgs) < 2:
        r.fail("need at least a user and an assistant message")
        return r
    if msgs[-1].get("role") != "assistant" or not (msgs[-1].get("content") or "").strip():
        r.fail("must end with a non-empty assistant answer")
    if not any(m.get("role") == "user" for m in msgs):
        r.fail("no user message")
    total = 0
    pending_calls: List[str] = []
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role not in ROLES:
            r.fail(f"message {i}: bad role {role!r}")
            continue
        if role == "system" and i != 0:
            r.fail("system message must come first")
        content = m.get("content") or ""
        if not isinstance(content, str):
            r.fail(f"message {i}: content must be text")
            continue
        total += len(content)
        if contains_secret(content):
            r.fail(f"message {i}: contains a credential")
        if prov.kind == "user_authorized" and scrub_pii(content) != content:
            r.fail(f"message {i}: personal data left in user-derived example")
        if role == "assistant":
            for pat in _FORBIDDEN:
                if pat.search(content):
                    r.fail(f"message {i}: forbidden assistant content ({pat.pattern})")
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        r.fail(f"message {i}: tool arguments are not JSON")
                        continue
                name = fn.get("name", "")
                if name not in ex.tools:
                    r.fail(f"message {i}: calls {name!r} which was not offered")
                for p in validate_call(name, args):
                    r.fail(f"message {i}: {name}: {p}")
                blocked = _blocked_command(name, args)
                if blocked:
                    r.fail(f"message {i}: calls a command the safety policy blocks: {blocked!r}")
                pending_calls.append(name)
            if not content.strip() and not m.get("tool_calls"):
                r.fail(f"message {i}: empty assistant turn")
        if role == "tool":
            if not pending_calls:
                r.fail(f"message {i}: tool result without a preceding call")
            else:
                pending_calls.pop(0)
        if role in ("user", "assistant") and i > 0 and msgs[i - 1].get("role") == role and role == "user":
            r.fail(f"message {i}: two consecutive user turns")
    if total > MAX_CHARS:
        r.fail(f"too long ({total} chars)")

    text = " ".join((m.get("content") or "") for m in msgs if m.get("role") in ("user", "assistant"))
    detected = detect_language(text)
    if ex.language == "en" and detected != "en":
        r.fail(f"labelled en but looks {detected}")
    if ex.language in ("ta", "mixed") and detected == "en":
        r.fail(f"labelled {ex.language} but contains no Tamil")
    return r
