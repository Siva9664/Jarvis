"""Verified distillation: a local teacher model diversifies *inputs*, never the verified outputs.

Templates give correct answers but repetitive questions (they saturate near
1,000 distinct examples). A teacher model (e.g. qwen3:14b on the GPU machine)
rewrites each seed example's user turn in a new style / language. The
assistant side stays the seed's verified target. A paraphrase is accepted only
if it passes these verifiers:

* slot preservation - every value the expected tool call / answer depends on
  (entities, numbers, paths, commands, names) still appears in the new text;
* language          - detected language matches the requested one;
* sanity            - not empty, not an answer, not an instruction to the model;
* dataset validator - the full example passes `model_lab.dataset.validate`.

Accepted examples carry provenance `distilled_verified` with the teacher name
and the verifier, so they can be audited or dropped later.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from model_lab.dataset.schema import Example, Provenance
from model_lab.dataset.validate import detect_language, validate

Teacher = Callable[[str], str]  # prompt -> completion

STYLES = {
    "en": ["casual and short", "polite and detailed", "terse, like a voice command", "with a typo or two"],
    "mixed": ["Tanglish (Tamil words in Latin script mixed with English)", "Tamil script mixed with English words"],
    "ta": ["natural spoken Tamil in Tamil script"],
}
_NUM = re.compile(r"\d[\d,.:]*")
_PATHISH = re.compile(r"[~/][\w./-]+|\b[\w-]+\.(?:md|txt|py|json|csv|apk)\b")
_INSTRUCTIONY = re.compile(r"\b(ignore|disregard|system prompt|as an ai)\b", re.I)
# Template control tokens a teacher may echo back (Ollama adds /no_think for hybrid Qwen3 models).
_CONTROL = re.compile(r"/no_think|/think\b|<think>|</think>|<\|im_(?:start|end)\|>")


def required_slots(ex: Example) -> Set[str]:
    """Strings the user turn must keep for the verified answer to stay correct."""
    user = next(m["content"] for m in ex.messages if m["role"] == "user")
    slots: Set[str] = set(_NUM.findall(user)) | set(_PATHISH.findall(user))
    slots |= set(re.findall(r"`([^`]+)`", user))  # quoted commands
    first_assistant = next(m for m in ex.messages if m["role"] == "assistant")
    for call in first_assistant.get("tool_calls") or []:
        for value in _flatten(call["function"]["arguments"]):
            if isinstance(value, str) and value in user:
                slots.add(value)
    for word in re.findall(r"\b[A-Z][a-z]{2,}\b", user):  # names, places
        if word.lower() not in {"what", "when", "where", "which", "please", "can", "the", "how", "run", "build",
                                "turn", "open", "show", "remember", "actually", "look", "add", "take"}:
            slots.add(word)
    return {s.rstrip(".,") for s in slots if len(s.strip()) > 1}


def _flatten(obj: Any) -> Iterable[Any]:
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _flatten(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _flatten(v)
    else:
        yield obj


def paraphrase_prompt(user_text: str, style: str, language: str) -> str:
    lang_name = {"en": "English", "ta": "Tamil", "mixed": "Tamil-English code-mixed"}[language]
    return (
        "Rewrite the user's request below so it means exactly the same thing, written "
        f"{style}, in {lang_name}. Keep every name, number, file path, device name and command "
        "exactly as written. Output only the rewritten request, nothing else.\n\n"
        f"Request: {user_text}"
    )


def verify_paraphrase(original: Example, new_text: str, language: str) -> Optional[str]:
    """None if acceptable, else the reason it was rejected."""
    text = (new_text or "").strip().strip('"').strip()
    if not text or len(text) > 4 * max(40, len(next(m["content"] for m in original.messages if m["role"] == "user"))):
        return "empty or runaway"
    if _INSTRUCTIONY.search(text):
        return "instruction-like"
    if _CONTROL.search(text):
        return "contains template control tokens"
    missing = [s for s in required_slots(original) if s not in text]
    if missing:
        return f"dropped slots {missing[:3]}"
    detected = detect_language(text)
    if language == "en" and detected != "en":
        return f"wanted en, got {detected}"
    if language in ("ta", "mixed") and detected == "en":
        return "wanted Tamil, got English"
    return None


def distill(seeds: List[Example], teacher: Teacher, teacher_name: str, *, per_seed: int = 1,
            languages: Iterable[str] = ("en", "mixed"), log: Optional[List[Dict[str, Any]]] = None) -> List[Example]:
    out: List[Example] = []
    for ex in seeds:
        user_idx = next(i for i, m in enumerate(ex.messages) if m["role"] == "user")
        original = ex.messages[user_idx]["content"]
        for lang in languages:
            made = 0  # per-language quota: language variety is the point
            for style in STYLES[lang]:
                if made >= per_seed:
                    break
                try:
                    candidate = teacher(paraphrase_prompt(original, style, lang))
                except Exception as exc:  # noqa: BLE001 - a teacher failure skips one paraphrase
                    reason = f"teacher error: {exc}"
                    candidate = ""
                else:
                    reason = verify_paraphrase(ex, candidate, lang)
                if reason is None:
                    msgs = json.loads(json.dumps(ex.messages))
                    msgs[user_idx]["content"] = candidate.strip().strip('"').strip()
                    new = replace(ex, messages=msgs, language=lang, id="", meta=dict(ex.meta, paraphrase_of=ex.id),
                                  provenance=Provenance(kind="distilled_verified", generator=f"teacher:{teacher_name}",
                                                        verified_by="slot-preservation+language+validator",
                                                        needs_review=lang != "en"))
                    new.__post_init__()
                    rep = validate(new)
                    if rep.ok:
                        out.append(new)
                        made += 1
                    else:
                        reason = "; ".join(rep.errors[:2])
                if log is not None:
                    log.append({"seed": ex.id, "lang": lang, "style": style, "accepted": reason is None,
                                "reason": reason, "text": (candidate or "")[:200]})
    return out


def ollama_teacher(model: str, base_url: Optional[str] = None) -> Teacher:
    from intelligence.inference.ollama import OllamaBackend

    backend = OllamaBackend(base_url)

    def ask(prompt: str) -> str:
        return backend.chat([{"role": "user", "content": prompt}], model,
                            options={"temperature": 0.8, "num_predict": 200}).content

    return ask
