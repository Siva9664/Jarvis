"""Hardware-aware training plan: what this machine can actually train.

Measures CPU, RAM, GPU / VRAM and disk (via `intelligence.hardware.detect`)
and derives the method, the largest model it can fine-tune, batch / sequence
settings, and — when the hardware falls short — the exact missing resources.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from intelligence.hardware import HardwareProfile, detect
from model_lab.candidates import CANDIDATES, Candidate


@dataclass
class TrainingPlan:
    method: str  # lora_gpu_bf16 | qlora_gpu_4bit | lora_cpu_fp32 | none
    device: str  # cuda | cpu
    max_params_b: float
    seq_len: int
    batch_size: int
    grad_accum: int
    dtype: str
    candidates: List[str]
    smoke_test_model: Optional[str]
    blockers: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    hardware: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _fits(c: Candidate, max_b: float) -> bool:
    return c.trainable_here_without_approval and c.params_b <= max_b


def plan_training(hw: Optional[HardwareProfile] = None) -> TrainingPlan:
    hw = hw or detect()
    vram = hw.best_gpu_memory_mb
    ram_free = hw.ram_available_mb
    blockers: List[str] = []
    notes: List[str] = []

    if hw.has_trainable_gpu and vram >= 20_000:
        method, device, max_b, seq, bs, ga, dtype = "lora_gpu_bf16", "cuda", 4.7, 2048, 4, 4, "bfloat16"
    elif hw.has_trainable_gpu and vram >= 10_000:
        method, device, max_b, seq, bs, ga, dtype = "qlora_gpu_4bit", "cuda", 4.7, 2048, 2, 8, "bfloat16"
        notes.append("bf16 LoRA up to ~2B; QLoRA (bitsandbytes 4-bit) for 4B-class models.")
    elif hw.has_trainable_gpu and vram >= 6_000:
        method, device, max_b, seq, bs, ga, dtype = "qlora_gpu_4bit", "cuda", 2.3, 1024, 1, 16, "bfloat16"
    else:
        # CPU: fp32 LoRA. Weights (4 B/param) + activations must fit in free RAM with headroom.
        method, device, dtype = "lora_cpu_fp32", "cpu", "float32"
        usable_gb = max(0.0, ram_free / 1024 - 2.0)
        max_b = round(min(1.0, usable_gb / 6.0), 2)  # ~6 GB per 1B params incl. activations at seq 512
        seq, bs, ga = 512, 1, 8
        blockers.append("No CUDA GPU: QLoRA (bitsandbytes) and bf16 training are unavailable.")
        blockers.append(f"Free RAM {ram_free} MB limits CPU LoRA to ~{max_b}B parameters at seq 512.")
        blockers.append("Fine-tuning Qwen3.5-2B/4B needs a CUDA GPU with >=10 GB VRAM (QLoRA) or >=20 GB (bf16 LoRA).")
        if max_b < 0.1:
            method = "none"
            blockers.append("Not enough free RAM for any training run; close applications or use the GPU machine.")
    if hw.disk_free_gb < 20:
        blockers.append(f"Only {hw.disk_free_gb:.0f} GB disk free; a 4B run with checkpoints needs ~20 GB.")
    if hw.battery_percent is not None and not hw.on_ac_power:
        blockers.append("On battery: training refuses to start until AC power is connected.")

    fitting = [c for c in CANDIDATES if _fits(c, max_b)]
    smoke = min(fitting, key=lambda c: c.params_b).hf_id if fitting else None
    return TrainingPlan(method=method, device=device, max_params_b=max_b, seq_len=seq, batch_size=bs,
                        grad_accum=ga, dtype=dtype, candidates=[c.hf_id for c in fitting],
                        smoke_test_model=smoke, blockers=blockers, notes=notes, hardware=hw.to_dict())
