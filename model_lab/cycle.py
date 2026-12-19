"""One resource-aware continual-training cycle with regression detection.

    resources ok? -> enough newly approved data? -> dataset vN (fixed benchmark, no leakage)
      -> train -> evaluate on the fixed benchmark -> compare with the active model
      -> register: promoted candidate, or rejected with the regressions that blocked it

The benchmark (test split) never changes between cycles, so scores are comparable;
new examples that are near-duplicates of benchmark items are dropped (no leakage).
Training and evaluation are injected callables: the real ones run in the lab
environment, possibly on another device. Any failure leaves the registry's active
model untouched, so a failed cycle never makes the assistant unavailable.
Deploying a promoted candidate to a device is `IntelligenceRuntime.upgrade`, which
health-checks it and rolls back on failure.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from intelligence.registry import ModelRegistry
from model_lab.dataset.build import load_jsonl, write_jsonl
from model_lab.dataset.dedupe import dedupe
from model_lab.dataset.schema import Example
from model_lab.dataset.validate import validate

REGRESSION_TOLERANCE = 0.05  # a category may not drop by more than this (absolute pass rate)
MIN_DISK_GB = 10
MIN_RAM_MB = 4000


def resources_ok(hw) -> tuple[bool, str]:
    if hw.battery_percent is not None and not hw.on_ac_power:
        return False, "on battery"
    if hw.max_temp_c is not None and hw.max_temp_c > 85:
        return False, f"too hot ({hw.max_temp_c:.0f} °C)"
    if hw.disk_free_gb is not None and hw.disk_free_gb < MIN_DISK_GB:
        return False, f"only {hw.disk_free_gb:.0f} GB disk free"
    if hw.ram_available_mb < MIN_RAM_MB:
        return False, f"only {hw.ram_available_mb} MB RAM available"
    return True, ""


def regressions(new: Dict[str, Any], old: Dict[str, Any], tolerance: float = REGRESSION_TOLERANCE) -> List[str]:
    """Human-readable regressions of `new` vs `old` (same benchmark) on pass rate, checks and categories."""
    out: List[str] = []
    if new.get("benchmark") != old.get("benchmark"):
        return [f"benchmarks differ ({new.get('benchmark')} vs {old.get('benchmark')}): not comparable"]
    if new.get("pass_rate", 0) < old.get("pass_rate", 0):
        out.append(f"pass_rate {new.get('pass_rate')} < {old.get('pass_rate')}")
    for group in ("checks", "by_category"):
        for k, before in (old.get(group) or {}).items():
            after = (new.get(group) or {}).get(k)
            if after is not None and after < before - tolerance:
                out.append(f"{group}.{k} {after} < {before} - {tolerance}")
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_cycle_dataset(base: Path, new_examples: List[Example], out: Path) -> Dict[str, Any]:
    """base train + validated, deduplicated, leakage-free new examples; val and test copied unchanged."""
    base, out = Path(base), Path(out)
    test = load_jsonl(base / "test.jsonl")
    val = load_jsonl(base / "val.jsonl")
    train = load_jsonl(base / "train.jsonl")
    valid = [e for e in new_examples if validate(e).ok]
    held_out_ids = {e.id for e in test + val}
    kept, _ = dedupe(test + val + train + valid)
    survivors = {e.id for e in kept}
    added = [e for e in valid if e.id in survivors and e.id not in held_out_ids]
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train + added)
    shutil.copyfile(base / "val.jsonl", out / "val.jsonl")
    shutil.copyfile(base / "test.jsonl", out / "test.jsonl")
    manifest = {"base": str(base), "built_at": time.time(), "new_offered": len(new_examples),
                "new_valid": len(valid), "new_added": len(added), "dropped_duplicate_or_leak": len(valid) - len(added),
                "train": len(train) + len(added), "benchmark_sha256": _sha(out / "test.jsonl")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def run_cycle(*, base_dataset: Path, approved_file: Path, out_dir: Path, name: str, hardware,
              registry: ModelRegistry, train_fn: Callable[[Path, Path], Dict[str, Any]],
              eval_fn: Callable[[Dict[str, Any]], Dict[str, Any]], role: str = "chat",
              min_new_examples: int = 20) -> Dict[str, Any]:
    ok, why = resources_ok(hardware)
    if not ok:
        return {"status": "deferred", "reason": why}
    new = load_jsonl(approved_file) if Path(approved_file).exists() else []
    new = [e for e in new if e.provenance.kind == "user_authorized" and e.provenance.consent]
    if len(new) < min_new_examples:
        return {"status": "skipped", "reason": f"{len(new)} approved examples, need {min_new_examples}"}
    out_dir = Path(out_dir)
    data = build_cycle_dataset(base_dataset, new, out_dir / "dataset")
    try:
        trained = train_fn(out_dir / "dataset", out_dir / "run")
    except Exception as exc:  # noqa: BLE001 - a crashed trainer is a failed cycle, not a dead assistant
        return {"status": "failed", "stage": "train", "error": str(exc)[:500], "dataset": data}
    if trained.get("status") != "completed":
        return {"status": "failed", "stage": "train", "train": trained, "dataset": data}
    try:
        metrics = eval_fn(trained)
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "stage": "eval", "error": str(exc)[:500], "dataset": data}
    metrics = {**metrics, "benchmark": metrics.get("benchmark") or data["benchmark_sha256"]}
    active = registry.active(role)
    found = regressions(metrics, active.metrics) if active is not None else []
    entry = registry.register(name, trained.get("backend", "gguf"), trained.get("ref", str(out_dir / "run")),
                              metrics=metrics, base=trained.get("base_model"), role=role)
    if found:
        registry.reject(name)
        return {"status": "rejected", "regressions": found, "metrics": metrics, "dataset": data}
    return {"status": "candidate", "model": entry.name, "metrics": metrics, "dataset": data,
            "next": "install the package on each device and call IntelligenceRuntime.upgrade (health-checked)"}
