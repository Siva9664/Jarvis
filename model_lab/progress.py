"""Training progress for apps: read run directories without importing torch.

A run directory (see `model_lab.train.lora`) holds config.json, metrics.jsonl
(one line per optimizer step), checkpoints/ and, when finished, result.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _tail_jsonl(path: Path, n: int) -> List[Dict[str, Any]]:
    try:
        lines = path.read_text().splitlines()[-n:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _is_locked(run: Path) -> bool:
    """True while a trainer process holds the run's lock."""
    from model_lab.runlock import AlreadyRunning, RunLock

    if not (run / ".lock").exists():
        return False
    try:
        with RunLock(run / ".lock"):
            return False
    except AlreadyRunning:
        return True


def run_status(run: Path, points: int = 50) -> Optional[Dict[str, Any]]:
    run = Path(run)
    try:
        cfg = json.loads((run / "config.json").read_text())
    except (OSError, ValueError):
        return None
    metrics = _tail_jsonl(run / "metrics.jsonl", points)
    result = None
    if (run / "result.json").exists():
        try:
            result = json.loads((run / "result.json").read_text())
        except ValueError:
            result = None
    ckpts = sorted(p.name for p in (run / "checkpoints").glob("step-*")) if (run / "checkpoints").is_dir() else []
    last = metrics[-1] if metrics else {}
    max_steps = cfg.get("max_steps") or 0
    if result:
        status = str(result.get("status", ""))
        state = "finished" if status == "completed" else status or "unknown"
    elif (run / "paused.json").exists():
        state = "paused"
    else:
        state = "running" if _is_locked(run) else ("interrupted" if metrics else "not started")
    return {"run": run.name, "base_model": Path(cfg.get("base_model", "")).name, "dataset": cfg.get("dataset_dir"),
            "state": state, "step": last.get("step", 0), "max_steps": max_steps,
            "progress": round(last.get("step", 0) / max_steps, 3) if max_steps else None,
            "loss": last.get("loss"), "val_loss": next((m["val_loss"] for m in reversed(metrics) if "val_loss" in m),
                                                       None),
            "curve": [{"step": m["step"], "loss": m["loss"]} for m in metrics], "checkpoints": ckpts,
            "result": {k: result.get(k) for k in ("status", "steps", "val_loss_before", "val_loss_after",
                                                  "wall_s_this_session", "tokens_per_s_this_session")}
            if result else None}


def all_runs(root: Optional[Path] = None) -> List[Dict[str, Any]]:
    if root is None:
        from model_lab import lab_dir

        root = lab_dir() / "runs"
    root = Path(root)
    if not root.is_dir():
        return []
    runs = [run_status(d) for d in sorted(root.iterdir()) if d.is_dir()]
    return [r for r in runs if r]
