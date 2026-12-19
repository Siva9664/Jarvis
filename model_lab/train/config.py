"""Training run configuration (JSON on disk, so a run is reproducible and resumable)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional


def expand(path: str) -> str:
    if "$JARVIS_LAB_DIR" in path:
        from model_lab import lab_dir

        path = path.replace("$JARVIS_LAB_DIR", str(lab_dir()))
    return os.path.expanduser(path)


@dataclass
class TrainConfig:
    base_model: str  # local directory or HF id
    dataset_dir: str  # directory with train.jsonl / val.jsonl
    output_dir: str  # run directory: checkpoints/, adapter/, metrics.jsonl
    method: str = "lora"
    device: str = "cpu"
    dtype: str = "float32"
    seq_len: int = 512
    batch_size: int = 1  # 0 = pick from free memory; the resolved value is saved with the run
    grad_accum: int = 8  # with batch_size 0: the *effective* batch, split into what fits
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_steps: int = 200  # optimizer steps
    epochs: Optional[float] = None  # if set, overrides max_steps
    eval_every: int = 50
    save_every: int = 25
    keep_checkpoints: int = 3
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                "gate_proj", "up_proj", "down_proj"])
    gradient_checkpointing: bool = True
    seed: int = 16
    threads: Optional[int] = None
    max_eval_examples: int = 64
    # Stop (after checkpointing) if the machine gets too hot / goes on battery.
    max_temp_c: float = 90.0
    require_ac_power: bool = True
    min_ram_mb: int = 1000
    # Instead of stopping, checkpoint and wait this long for power / cooling / memory to recover.
    max_pause_minutes: float = 0.0
    # Stop after this many evaluations without val-loss improvement (0 = off). The best adapter is kept either way.
    early_stop_patience: int = 0
    early_stop_min_delta: float = 0.002

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "TrainConfig":
        cfg = cls(**json.loads(Path(path).read_text()))
        for name in ("base_model", "dataset_dir", "output_dir"):  # $JARVIS_LAB_DIR / ~ keep configs portable
            setattr(cfg, name, expand(getattr(cfg, name)))
        return cfg
