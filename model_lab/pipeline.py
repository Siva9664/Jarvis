"""The whole experiment as resumable stages: smoke -> train -> export -> benchmark -> gate -> report.

Each stage is a separate process. A stage is done only if the process exited 0 *and* its check accepts an
artifact written by that process, so an old result file or a swallowed exit code can never pass for success.
State is kept in `<lab>/pipeline/<name>.json`; running the pipeline again continues after the last good stage.

Heavy stages wait for AC power, a cool machine and free memory. They run one at a time: every heavy lab command
also takes the machine-wide lock (`HEAVY_LOCK`), so a benchmark never shares the CPU with a training run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from model_lab import lab_dir
from model_lab.runlock import RunLock

EXIT_BUSY = 75  # another heavy job holds the machine lock: try again later
MAX_ATTEMPTS = 3  # for stages that end early because power or cooling was lost


def heavy_lock() -> RunLock:
    return RunLock(lab_dir() / ".heavy.lock")


@dataclass
class Stage:
    name: str
    argv: List[str]
    check: Callable[[float], Dict[str, Any]]  # (stage start time) -> {"ok": bool, ...}
    needs: List[str] = field(default_factory=list)
    heavy: bool = True


def fresh_json(path: Path, since: float) -> Optional[Dict[str, Any]]:
    """The file's content if it was written after `since`, else None."""
    try:
        if path.stat().st_mtime < since:
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Pipeline:
    def __init__(self, name: str, stages: List[Stage], *, ready: Optional[Callable[[], tuple]] = None,
                 max_wait_s: float = 12 * 3600, poll_s: float = 30, log: Callable[[str], None] = print):
        self.name, self.stages, self.max_wait_s, self.poll_s, self.log = name, stages, max_wait_s, poll_s, log
        self.ready = ready or self._hardware_ready
        self.dir = lab_dir() / "pipeline"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / f"{name}.json"
        try:
            self.state: Dict[str, Any] = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            self.state = {}

    @staticmethod
    def _hardware_ready() -> tuple:
        from intelligence.hardware import detect
        from model_lab.cycle import resources_ok

        return resources_ok(detect())

    def _save(self, stage: str, **values: Any) -> None:
        self.state[stage] = {**self.state.get(stage, {}), **values}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, default=str))
        os.replace(tmp, self.state_path)

    def _wait_ready(self, stage: str, deadline: float) -> bool:
        last = None
        while True:
            ok, why = self.ready()
            if ok:
                return True
            if why != last:
                self.log(f"[{stage}] waiting: {why}")
                self._save(stage, status="waiting", reason=why)
                last = why
            if time.time() > deadline:
                return False
            time.sleep(self.poll_s)

    def run(self) -> Dict[str, str]:
        with RunLock(self.dir / f"{self.name}.lock"):
            deadline = time.time() + self.max_wait_s
            for stage in self.stages:
                if self.state.get(stage.name, {}).get("status") == "done":
                    self.log(f"[{stage.name}] already done")
                    continue
                unmet = [n for n in stage.needs if self.state.get(n, {}).get("status") != "done"]
                if unmet:
                    self._save(stage.name, status="skipped", reason=f"needs {', '.join(unmet)}")
                    self.log(f"[{stage.name}] skipped: needs {', '.join(unmet)}")
                    continue
                self._run_stage(stage, deadline)
                if self.state[stage.name]["status"] == "waiting":
                    break  # out of time: later stages would wait for the same thing
            return {s.name: self.state.get(s.name, {}).get("status", "pending") for s in self.stages}

    def _run_stage(self, stage: Stage, deadline: float) -> None:
        attempts = 0
        while True:
            if stage.heavy and not self._wait_ready(stage.name, deadline):
                return
            started = time.time()
            log_path = self.dir / f"{self.name}-{stage.name}.log"
            self.log(f"[{stage.name}] started {time.strftime('%H:%M:%S')} (log: {log_path})")
            self._save(stage.name, status="running", started_at=started, reason=None, log=str(log_path))
            with open(log_path, "a") as fh:
                code = subprocess.run(stage.argv, stdout=fh, stderr=subprocess.STDOUT).returncode
            if code == EXIT_BUSY and time.time() < deadline:
                self._save(stage.name, status="waiting", reason="another heavy lab job is running")
                time.sleep(self.poll_s)
                continue
            try:
                verdict = stage.check(started) if code == 0 else {"ok": False, "problems": [f"exit code {code}"]}
            except Exception as exc:  # noqa: BLE001 - a check that cannot run has not passed
                verdict = {"ok": False, "problems": [f"check failed: {exc}"]}
            self._save(stage.name, status="done" if verdict.get("ok") else "failed", exit_code=code,
                       finished_at=time.time(), wall_s=round(time.time() - started, 1), result=verdict)
            self.log(f"[{stage.name}] {self.state[stage.name]['status']} in {time.time() - started:.0f}s"
                     + ("" if verdict.get("ok") else f": {verdict.get('problems')}"))
            attempts += 1
            # Lost power/cooling mid-stage: trainers resume from their checkpoint, so try again when ready.
            if verdict.get("ok") or not stage.heavy or self.ready()[0] or attempts >= MAX_ATTEMPTS:
                return


# --- the phase 16 experiment ---------------------------------------------------------------------------

def check_training(run: Path) -> Callable[[float], Dict[str, Any]]:
    from model_lab.smoke import check_result, read_result

    return lambda since: check_result(read_result(run), since=since)


def check_json(path: Path, ok: Callable[[Dict[str, Any]], bool], keys=()) -> Callable[[float], Dict[str, Any]]:
    def check(since: float) -> Dict[str, Any]:
        data = fresh_json(path, since)
        if data is None:
            return {"ok": False, "problems": [f"{path.name} was not written by this stage"]}
        good = ok(data)
        return {"ok": good, "problems": [] if good else [str(data)[:400]], **{k: data.get(k) for k in keys}}
    return check


def phase16_stages(main_config: Path, smoke_config: Path, benches: Dict[str, Path]) -> List[Stage]:
    from model_lab.train.config import TrainConfig

    lab, py = lab_dir(), [sys.executable, "-m", "model_lab"]
    smoke, main = TrainConfig.load(smoke_config), TrainConfig.load(main_config)
    run = Path(main.output_dir)
    name = f"jarvis-{run.name}"
    out = lab / "pipeline" / "out"
    out.mkdir(parents=True, exist_ok=True)

    def bench(tag: str, dataset: str, args: List[str], needs: List[str]) -> Stage:
        path = out / f"eval-{dataset}-{tag}.json"
        return Stage(f"eval-{dataset}-{tag}", py + ["eval", *args, "--dataset", str(benches[dataset]),
                                                     "--save-as", str(path)],
                     check_json(path, lambda d: d["n"] > 0 and d["errors"] <= 0.05 * d["n"],
                                ("n", "pass_rate", "errors", "benchmark")), needs)

    stages = [
        Stage("smoke-train", py + ["smoke", str(smoke_config), "--save-as", str(out / "smoke.json")],
              check_json(out / "smoke.json", lambda d: d["ok"], ("killed_at_step", "resumed_from", "val_loss_before",
                                                                 "val_loss_after"))),
        Stage("smoke-inference", py + ["eval", "hf", smoke.base_model, "--adapter",
                                       str(Path(smoke.output_dir) / "adapter"), "--dataset", smoke.dataset_dir,
                                       "--limit", "4", "--max-new-tokens", "64", "--save-as",
                                       str(out / "smoke-inference.json")],
              check_json(out / "smoke-inference.json", lambda d: d["n"] == 4 and d["errors"] == 0, ("n", "errors")),
              ["smoke-train"]),
        Stage("train", py + ["train", str(main_config)], check_training(run), ["smoke-inference"]),
        Stage("export-finetuned", py + ["export", str(run), "--name", name, "--keep-f16"],
              check_json(run / "export.json", lambda d: d.get("ok") is True), ["train"]),
    ]
    bases = {"smollm2-135m": "HuggingFaceTB__SmolLM2-135M-Instruct",
             "smollm2-360m": "HuggingFaceTB__SmolLM2-360M-Instruct", "qwen3-0.6b": "Qwen__Qwen3-0.6B",
             "qwen3.5-0.8b": "Qwen__Qwen3.5-0.8B", "qwen3-1.7b": "Qwen__Qwen3-1.7B"}
    for tag, hf in bases.items():
        pkg = lab / "packages" / f"{tag}-base"
        stages.append(Stage(f"export-{tag}", py + ["export-base", str(lab / "hf" / hf), f"{tag}-base",
                                                   "--quants", "Q4_K_M"],
                            check_json(pkg / "manifest.json", lambda d: bool(d.get("files")))))
    for ds in benches:
        base_file = lab / "packages" / "qwen3-0.6b-base" / "qwen3-0.6b-base-Q4_K_M.gguf"
        stages.append(bench("qwen3-0.6b-base-Q4_K_M", ds, ["gguf", str(base_file)], ["export-qwen3-0.6b"]))
        for quant in ("Q4_K_M", "Q5_K_M", "Q8_0", "F16"):
            path = lab / "f16" / f"{name}-F16.gguf" if quant == "F16" else lab / "packages" / name / f"{name}-{quant}.gguf"
            stages.append(bench(f"finetuned-{quant}", ds, ["gguf", str(path)], ["export-finetuned"]))
        gate = out / f"gate-{ds}.json"
        stages.append(Stage(f"gate-{ds}", py + ["gate", str(lab / "packages" / name), "--base",
                                                str(out / f"eval-{ds}-qwen3-0.6b-base-Q4_K_M.json"), "--candidate",
                                                str(out / f"eval-{ds}-finetuned-Q4_K_M.json"), "--save-as", str(gate)],
                            check_json(gate, lambda d: "verdict" in d, ("verdict", "regressions")),
                            [f"eval-{ds}-qwen3-0.6b-base-Q4_K_M", f"eval-{ds}-finetuned-Q4_K_M"], heavy=False))
        for tag in bases:
            if tag != "qwen3-0.6b":
                path = lab / "packages" / f"{tag}-base" / f"{tag}-base-Q4_K_M.gguf"
                stages.append(bench(f"{tag}-base-Q4_K_M", ds, ["gguf", str(path)], [f"export-{tag}"]))
        stages.append(bench("ollama-qwen3-4b", ds, ["ollama", "qwen3:4b"], []))
    return stages
