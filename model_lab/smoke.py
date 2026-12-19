"""Training smoke test on a real model: train, kill the process mid-run, resume from the checkpoint, verify.

The kill is SIGKILL (like a power cut), so nothing gets a chance to save. The resumed session must start from a
verified checkpoint, finish, and end with a lower validation loss than the untrained model.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

from model_lab.progress import _tail_jsonl
from model_lab.train.config import TrainConfig


def check_result(result: Dict[str, Any], since: float = 0.0) -> Dict[str, Any]:
    """Objective pass/fail for a training result. `since` rejects results of an earlier session."""
    problems = []
    if result.get("status") != "completed":
        problems.append(f"status is {result.get('status')!r}")
    if result.get("started_at", 0) < since:
        problems.append("result is from an earlier session")
    if not result.get("checkpoint_verified"):
        problems.append("checkpoint not verified")
    before, after = result.get("val_loss_before"), result.get("val_loss_after")
    if before is None or after is None or not after < before:
        problems.append(f"validation loss did not improve ({before} -> {after})")
    if not result.get("early_stopped") and result.get("steps") != result.get("max_steps"):
        problems.append(f"stopped at step {result.get('steps')} of {result.get('max_steps')}")
    return {"ok": not problems, "problems": problems,
            **{k: result.get(k) for k in ("status", "steps", "resumed_from", "val_loss_before", "val_loss_after",
                                          "adapter_step", "overfitting", "skipped_steps", "first_losses",
                                          "last_losses", "wall_s_this_session", "tokens_per_s_this_session")}}


def read_result(run: Path) -> Dict[str, Any]:
    try:
        return json.loads((Path(run) / "result.json").read_text())
    except (OSError, ValueError):
        return {}


def crash_and_resume(config: Path, kill_after_checkpoint: bool = True) -> Dict[str, Any]:
    cfg = TrainConfig.load(config)
    run = Path(cfg.output_dir)
    cmd = [sys.executable, "-m", "model_lab", "train", str(config)]
    report: Dict[str, Any] = {"run": str(run)}
    if kill_after_checkpoint and not any((run / "checkpoints").glob("step-*")):
        proc = subprocess.Popen(cmd, stdout=sys.stderr)
        try:
            while proc.poll() is None:
                rows = _tail_jsonl(run / "metrics.jsonl", 1)
                step = rows[-1]["step"] if rows else 0
                if step > cfg.save_every and any((run / "checkpoints").glob("step-*")):
                    proc.kill()
                    report["killed_at_step"] = step
                    break
                time.sleep(0.2)
        finally:
            if proc.poll() is None and "killed_at_step" not in report:
                proc.terminate()
            proc.wait()
        if "killed_at_step" not in report:
            return {**report, "ok": False, "problems": [f"training ended (exit {proc.returncode}) before it could be "
                                                        "interrupted"]}
        if (run / "result.json").exists():
            return {**report, "ok": False, "problems": ["a killed run left a result.json"]}
    started = time.time()
    code = subprocess.run(cmd, stdout=sys.stderr).returncode
    verdict = check_result(read_result(run), since=started)
    if code != 0:
        verdict["ok"] = False
        verdict["problems"].append(f"trainer exit code {code}")
    if "killed_at_step" in report and not verdict.get("resumed_from"):
        verdict["ok"] = False
        verdict["problems"].append("did not resume from a checkpoint")
    return {**report, **verdict}
