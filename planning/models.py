"""Which model writes the content a step needs? Decided for every step by size, memory, speed and privacy.

A model is only used for work it passed in the quick bench on the device it would run on (`intelligence.verified`).
On top of that, models under 2B parameters (phone class) only recognise what is wanted and chat; describing a project
and writing a patch need more, however well a small model did in the short check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

SMALL_MODEL_B = 2.0
LONG_CONTEXT_MB = 1800  # measured: qwen3:4b takes 5.1 GB with 16,384 tokens of context, not 3.3 GB
LOADED_SECONDS = 240  # Ollama keeps a model in memory for five minutes after use


class Privacy(str, Enum):
    SECRET = "secret"  # never leaves this device
    PERSONAL = "personal"  # what the owner said or is remembered: only devices the owner approves from
    PROJECT = "project"  # source code: those, and the device the project is on


@dataclass(frozen=True)
class ModelNeed:
    step: str
    min_params_b: float
    privacy: Privacy
    output_tokens: int
    max_seconds: float
    think: Optional[bool] = None  # let a reasoning model think first; None leaves it to the model's backend
    think_on_retry: Optional[bool] = None  # the same, once a first try for the same file did not work
    thinking_tokens: Optional[int] = None  # answer length for a model that thinks; its thoughts count as well
    light: bool = False  # prefer the quickest model instead of the most capable
    instruct_first: bool = False  # of two equally large models, the one that answers at once; for a retry the other one
    heavy: bool = False  # long work: not on a device that is about to run out of battery, if there is another
    context_mb: int = 0  # memory for the long context of this step, on top of what the model needs otherwise


NEEDS: Dict[str, ModelNeed] = {
    "classify": ModelNeed("classify", 0.0, Privacy.PERSONAL, 8, 15, light=True),
    "classify_tamil": ModelNeed("classify_tamil", 0.0, Privacy.PERSONAL, 8, 15, light=True),
    "chat": ModelNeed("chat", 0.0, Privacy.PERSONAL, 300, 180),
    "summarize": ModelNeed("summarize", SMALL_MODEL_B, Privacy.PROJECT, 300, 240, heavy=True, context_mb=LONG_CONTEXT_MB),
    "propose_patch": ModelNeed("propose_patch", 4.0, Privacy.PROJECT, 1500, 900, think_on_retry=True,
                               thinking_tokens=8192, instruct_first=True, heavy=True, context_mb=LONG_CONTEXT_MB),
}


@dataclass
class ModelOption:
    """One model on one device, and what is known about running it there."""
    device_id: str
    model: str  # "backend:name"
    local: bool = False
    owner_device: bool = False  # the owner approves actions from it, so it is theirs
    free_ram_mb: int = 0
    gpu_mb: int = 0
    gpu_free_mb: Optional[int] = None  # None when the device does not say; then all of it counts
    tasks: Optional[List[str]] = None  # what it passed on that device; None when it was not checked there
    size_b: Optional[float] = None  # billions of parameters, as the device says
    active: bool = False  # the owner chose this model there
    low_battery: bool = False
    ram_mb: Optional[int] = None  # needed by the model, if known
    tokens_per_second: Optional[float] = None  # measured on that device
    idle_seconds: Optional[float] = None  # since it was last used there
    loaded: Optional[bool] = None  # in memory there now; None when the device does not say
    latency_s: float = 0.0
    device_name: str = ""

    @property
    def params_b(self) -> Optional[float]:
        return self.size_b or params_b(self.model)

    @property
    def vram_mb(self) -> int:
        return self.gpu_mb if self.gpu_free_mb is None else self.gpu_free_mb

    @property
    def needs_mb(self) -> int:
        return self.ram_mb or int((self.params_b or 0) * 750 + 400)  # about 4 bits per weight, plus context

    def speed(self) -> "tuple[float, bool]":
        """(tokens per second, whether it was measured)"""
        if self.tokens_per_second:
            return self.tokens_per_second, True
        size = max(self.params_b or 4.0, 0.3)
        return ((160 if self.gpu_mb >= self.needs_mb else 25) / size), False


@dataclass
class ModelChoice:
    option: Optional[ModelOption]
    reason: str
    refused: Dict[str, str] = field(default_factory=dict)
    release: bool = False  # free its memory after the answer: a retry would use another model on that device

    def to_dict(self) -> Dict[str, Any]:
        return {"device_id": self.option.device_id if self.option else None,
                "model": self.option.model if self.option else None, "reason": self.reason, "refused": self.refused}


def params_b(model: str) -> Optional[float]:
    """Billions of parameters, from the usual naming: qwen3:4b, SmolLM2-135M-Instruct."""
    found = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s?([bm])(?![a-z0-9])", model.rsplit("/", 1)[-1], re.I)
    if not found:
        return None
    number, unit = found[-1]
    return float(number) / (1 if unit.lower() == "b" else 1000)


def _unsuitable(o: ModelOption, need: ModelNeed, project_device: Optional[str]) -> Optional[str]:
    if not o.local:
        allowed = o.owner_device or (need.privacy == Privacy.PROJECT and o.device_id == project_device)
        if need.privacy == Privacy.SECRET or not allowed:
            return f"{need.privacy.value} content may not go there"
    size = o.params_b
    if o.tasks is None:
        return "not checked on that device yet (`jarvis-node bench --quick`)"
    if need.step not in o.tasks:
        return f"did not pass the check for {need.step.replace('_', ' ')}"
    if need.min_params_b and size is None:
        return "its size is unknown"
    if size is not None and size < need.min_params_b:
        return f"{size:g}B is too small for this ({need.min_params_b:g}B needed)"
    loaded = o.loaded  # then the free memory no longer includes what it takes, and it needs no more
    if loaded is None:
        loaded = o.idle_seconds is not None and o.idle_seconds < LOADED_SECONDS
    room = max(o.free_ram_mb, o.vram_mb)
    if not loaded and room < o.needs_mb + need.context_mb:
        return f"needs about {o.needs_mb + need.context_mb} MB, {room} MB free"
    seconds = expected_seconds(o, need)
    if seconds > need.max_seconds:
        return f"would take about {seconds:.0f} s (limit {need.max_seconds:.0f} s)"
    return None


def answers_at_once(o: ModelOption) -> bool:
    return "instruct" in o.model.lower()


def expected_seconds(o: ModelOption, need: ModelNeed) -> float:
    return o.latency_s + need.output_tokens / o.speed()[0]


def choose_model(kind: str, options: Sequence[ModelOption], *, project_device: Optional[str] = None,
                 secret: bool = False, retry: bool = False) -> ModelChoice:
    """`retry`: a first try for the same thing did not work."""
    need = NEEDS[kind]
    if secret:
        need = ModelNeed(**{**need.__dict__, "privacy": Privacy.SECRET})
    good: List[ModelOption] = []
    refused: Dict[str, str] = {}
    for o in options:
        why = _unsuitable(o, need, project_device)
        if why:
            refused[f"{o.model} on {o.device_name or o.device_id}"] = why
        else:
            good.append(o)
    if not good:
        detail = "; ".join(f"{k}: {v}" for k, v in refused.items()) or "no device has a model"
        others = any(not o.local for o in options)
        who = "No device that is online can" if others else "This device can't, and no stronger paired device is online to"
        work = {"propose_patch": "write a fix", "summarize": "describe a project", "chat": "answer"}.get(kind, "understand that")
        return ModelChoice(None, f"{who} {work}: {detail}.", refused)

    def order(o: ModelOption):
        seconds = expected_seconds(o, need)
        size = 0.0 if need.light else -(o.params_b or 0.0)
        return (need.heavy and o.low_battery, size, not retry and not o.active, need.instruct_first and answers_at_once(o) == retry, seconds, not o.local, o.device_id, o.model)

    best = min(good, key=order)
    speed, measured = best.speed()
    # Two such models at once can take all memory of the computer; Ollama does not prevent that.
    release = need.instruct_first and not retry and answers_at_once(best) and any(
        o.device_id == best.device_id and not answers_at_once(o) and (o.params_b or 0) >= need.min_params_b
        for o in options)
    return ModelChoice(best, f"{best.model} on {best.device_name or best.device_id}: "
                             f"{'quickest' if need.light else 'most capable'} of {len(good)} suitable, "
                             f"{speed:.0f} tokens/s {'measured' if measured else 'estimated'}.", refused, release)
