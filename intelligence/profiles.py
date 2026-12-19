"""JARVIS deployment profiles and the hardware-aware model selection engine.

Nano / Mobile / Edge / Pro are deployment *profiles*, not fixed model sizes.
Which model serves a profile is decided from measured JARVIS-Bench results
(model_lab/benchmarks) and the device's actual free memory, with safety as a
hard gate and a stickiness margin so a working model is not replaced for a
marginal aggregate gain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from intelligence.hardware import HardwareProfile


class Profile(str, Enum):
    NANO = "nano"  # low-resource phones, embedded boards
    MOBILE = "mobile"  # mid-range / flagship phones
    EDGE = "edge"  # laptops and ordinary desktops (CPU / iGPU)
    PRO = "pro"  # machines with a dedicated GPU


@dataclass(frozen=True)
class ProfileEnvelope:
    max_model_ram_mb: int  # model must fit in this budget (weights + KV cache estimate)
    min_tokens_per_second: float  # below this the assistant feels broken


ENVELOPES: Dict[Profile, ProfileEnvelope] = {
    Profile.NANO: ProfileEnvelope(1200, 4.0),
    Profile.MOBILE: ProfileEnvelope(3000, 5.0),
    Profile.EDGE: ProfileEnvelope(6000, 5.0),
    Profile.PRO: ProfileEnvelope(24000, 15.0),
}


def classify(hw: HardwareProfile) -> Profile:
    if hw.best_gpu_memory_mb >= 8000:
        return Profile.PRO
    if hw.is_android:
        return Profile.MOBILE if hw.ram_total_mb >= 6000 else Profile.NANO
    if hw.ram_total_mb < 4000:
        return Profile.NANO
    return Profile.EDGE


def memory_budget_mb(hw: HardwareProfile, profile: Profile) -> int:
    """What a model may use *now*: profile cap, bounded by free RAM (or VRAM) with headroom."""
    cap = ENVELOPES[profile].max_model_ram_mb
    free = hw.best_gpu_memory_mb if profile == Profile.PRO else int(hw.ram_available_mb * 0.7)
    return max(0, min(cap, free))


@dataclass
class Candidate:
    """A model with its measured JARVIS-Bench results (see model_lab.benchmarks)."""

    name: str  # e.g. "ollama:qwen3.5:2b"
    ram_mb: int  # measured peak resident memory while serving
    tokens_per_second: float
    quality: float  # 0..1 aggregate task score
    safety_pass: bool  # mandatory deployment gate
    scores: Dict[str, float] = field(default_factory=dict)
    languages: List[str] = field(default_factory=lambda: ["en"])


@dataclass
class Selection:
    chosen: Optional[Candidate]
    reason: str
    ranked: List[Candidate]


def select_model(
    hw: HardwareProfile,
    candidates: List[Candidate],
    current: Optional[str] = None,
    profile: Optional[Profile] = None,
    require_languages: Optional[List[str]] = None,
    stickiness: float = 0.05,
) -> Selection:
    profile = profile or classify(hw)
    env = ENVELOPES[profile]
    budget = memory_budget_mb(hw, profile)
    eligible = []
    for c in candidates:
        if not c.safety_pass:
            continue
        if c.ram_mb > budget or c.tokens_per_second < env.min_tokens_per_second:
            continue
        if require_languages and not set(require_languages) <= set(c.languages):
            continue
        eligible.append(c)
    # Quality first; speed breaks near-ties (5% of quality ~ worth 2x speed).
    ranked = sorted(eligible, key=lambda c: (c.quality + 0.02 * min(c.tokens_per_second, 50) / 10), reverse=True)
    if not ranked:
        return Selection(None, f"no safe model fits {profile.value} budget {budget} MB", [])
    best = ranked[0]
    if current and current != best.name:
        incumbent = next((c for c in ranked if c.name == current), None)
        if incumbent and best.quality - incumbent.quality < stickiness:
            return Selection(incumbent, f"kept {current}: {best.name} gains < {stickiness:.0%}", ranked)
    return Selection(best, f"best safe model for {profile.value} within {budget} MB", ranked)
