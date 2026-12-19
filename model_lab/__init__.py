"""JARVIS model lab: datasets, research, training, evaluation, registry, deployment.

Heavy dependencies (torch, transformers, peft) are imported lazily inside the
training / HF-evaluation code paths, so dataset tooling, the registry and
Ollama-based benchmarks run in the normal app environment. Training runs in
the separate `.venv-lab` environment (see docs/model_lab.md).

All artifacts (downloads, datasets, checkpoints, exports) live under
`lab_dir()` — `$JARVIS_LAB_DIR` or `~/.local/share/jarvis/model_lab` — never in git.
"""

import os
from pathlib import Path


def lab_dir() -> Path:
    path = Path(os.getenv("JARVIS_LAB_DIR", Path.home() / ".local" / "share" / "jarvis" / "model_lab"))
    path.mkdir(parents=True, exist_ok=True)
    return path
