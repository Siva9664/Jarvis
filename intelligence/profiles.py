"""Which stock model suits which class of device.

The class (from memory and GPU) only says which model to try first. What a model is then used for is measured on the
device itself with `jarvis-node bench --quick` (`intelligence.verified`): nothing is assumed from a model's size.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from intelligence.hardware import HardwareProfile

GB = 1024


class Profile(str, Enum):
    TINY = "tiny"  # phones and low-end laptops
    SMALL = "small"  # weaker laptops
    STANDARD = "standard"  # a laptop with 16 GB
    LARGE = "large"  # a computer with a real GPU


ORDER = list(Profile)


@dataclass(frozen=True)
class GgufFile:
    """One exact file, for devices without Ollama."""
    repo: str
    revision: str
    file: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.file}"


@dataclass(frozen=True)
class StockModel:
    tag: str  # in Ollama's library
    size: int  # bytes to download
    about: str
    gguf: Optional[GgufFile] = None


@dataclass(frozen=True)
class ProfileSpec:
    models: Tuple[StockModel, ...]  # the first one is offered; the others are worth having as well
    work: Tuple[str, ...]  # what this class is expected to do itself (`intelligence.verified.KINDS`)
    max_model_ram_mb: int  # weights and context
    min_tokens_per_second: float  # below this the assistant feels broken
    about: str


def _unsloth(name: str, revision: str, size: int, sha256: str) -> GgufFile:
    return GgufFile(f"unsloth/{name}-GGUF", revision, f"{name}-Q4_K_M.gguf", size, sha256)


QWEN_06B = StockModel("qwen3:0.6b", 522_653_277, "intents and short chat", _unsloth(
    "Qwen3-0.6B", "50968a4468ef4233ed78cd7c3de230dd1d61a56b", 396_705_472,
    "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"))
QWEN_17B = StockModel("qwen3:1.7b", 1_359_292_957, "intents, chat", _unsloth(
    "Qwen3-1.7B", "d7f544eead698dbd1f15126ef60b45a1e1933222", 1_107_409_472,
    "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"))
QWEN_4B = StockModel("qwen3:4b", 2_497_293_444, "thinks first: the second try when a patch did not work")
QWEN_4B_INSTRUCT = StockModel("qwen3:4b-instruct-2507-q4_K_M", 2_497_293_316, "answers at once: chat, plans, patches", _unsloth(
    "Qwen3-4B-Instruct-2507", "a06e946bb6b655725eafa393f4a9745d460374c9", 2_497_281_120,
    "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"))
QWEN_8B = StockModel("qwen3:8b", 5_225_387_677, "heavy patches, describing whole projects", _unsloth(
    "Qwen3-8B", "a6adef130ffb23ddaf1a62fec9dced968c9bc482", 5_027_784_512,
    "120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4"))
QWEN_14B = StockModel("qwen3:14b", 9_276_198_077, "the same, better, with 12 GB of GPU memory or more")

SPECS: Dict[Profile, ProfileSpec] = {
    Profile.TINY: ProfileSpec((QWEN_06B,), ("classify", "chat"), 1200, 4.0, "phones and low-end laptops"),
    Profile.SMALL: ProfileSpec((QWEN_17B,), ("classify", "chat"), 2500, 5.0, "weaker laptops"),
    Profile.STANDARD: ProfileSpec((QWEN_4B_INSTRUCT, QWEN_4B), ("classify", "chat", "summarize", "propose_patch"), 6000, 5.0,
                                  "laptops with 16 GB of memory"),
    Profile.LARGE: ProfileSpec((QWEN_8B, QWEN_14B), ("classify", "chat", "summarize", "propose_patch"), 24000, 15.0,
                               "computers with a GPU"),
}


def classify(hw: HardwareProfile) -> Profile:
    """Where to start. The quick bench decides whether it is right."""
    if hw.best_gpu_memory_mb >= 7.5 * GB:
        return Profile.LARGE
    if hw.is_android or hw.ram_total_mb < 5.5 * GB:
        return Profile.TINY
    return Profile.SMALL if hw.ram_total_mb < 11 * GB else Profile.STANDARD


def memory_budget_mb(hw: HardwareProfile, profile: Profile) -> int:
    """What a model may use *now*: profile cap, bounded by free RAM (or VRAM) with headroom."""
    cap = SPECS[profile].max_model_ram_mb
    free = hw.best_gpu_memory_mb if profile == Profile.LARGE else int(hw.ram_available_mb * 0.7)
    return max(0, min(cap, free))


def smaller(profile: Profile) -> Optional[Profile]:
    return ORDER[ORDER.index(profile) - 1] if profile != Profile.TINY else None


def shortfall(profile: Profile, results: List[Dict[str, Any]]) -> Optional[str]:
    """What this class should manage but the checked models of the device do not, or None."""
    spec = SPECS[profile]
    quick = [r for r in results if (r.get("tokens_per_second") or 0) >= spec.min_tokens_per_second]
    missing = [w for w in spec.work if not any(w in r["passed"] for r in quick)]
    if not missing:
        return None
    slow = [w for w in missing if any(w in r["passed"] for r in results)]
    return f"not passed: {', '.join(missing)}" + (f" (too slow: {', '.join(slow)})" if slow else "")


def measured(results: List[Dict[str, Any]]) -> Optional[Profile]:
    """The highest class whose work the checked models of this device really do, quickly enough."""
    return next((p for p in reversed(ORDER) if results and shortfall(p, results) is None), None)
