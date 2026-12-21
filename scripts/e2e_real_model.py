"""Phone -> GPU PC: "fix the failing tests in <project>", with a real local model writing the patch.

    python scripts/e2e_real_model.py --out trace.json [--after-training] [--repeat 2] [--only two_files]
                                     [--model qwen3:4b] [--think default|on|off|code] [--limit-minutes 30]

Two complete nodes on this computer (mutual TLS, policy gate, signed approvals). The phone has no model. The owner is
simulated (security/auto_approval.py, which only works for this script): every CONFIRM is granted, and recorded. `--scripted` replaces the model with fixed answers, to try out this
script itself; such a trace says so and is not a result.

Takes the machine-wide lab lock, so it never runs beside training or a benchmark. It starts no training.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.jarvis_agent.coding.patching import extract_code, patch_problem  # noqa: E402
from agent.jarvis_agent.node import JarvisNode  # noqa: E402
from intelligence.hardware import detect  # noqa: E402
from intelligence.inference.base import ChatResult  # noqa: E402
from intelligence.inference.ollama import OllamaBackend  # noqa: E402
from intelligence.runtime import IntelligenceRuntime  # noqa: E402
from intelligence.verified import KINDS  # noqa: E402
from model_lab import lab_dir  # noqa: E402
from planning.models import NEEDS  # noqa: E402
from security.auto_approval import AutoApprover  # noqa: E402
from security.scopes import Scope  # noqa: E402

CODE_START = "```python\n"
MODEL = "qwen3:4b"  # unless --model names another one
SCENARIOS: Dict[str, Dict[str, str]] = {
    "one_wrong_operator": {
        "calc.py": "def add(a, b):\n    return a - b\n\n\ndef double(a):\n    return a * 2\n",
        "test_calc.py": "from calc import add, double\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\n"
                        "def test_double():\n    assert double(4) == 8\n"},
    "crash_on_empty_input": {
        "stats.py": '"""Small helpers for marks."""\n\n\ndef mean(values):\n    return sum(values) / len(values)\n\n\n'
                    "def highest(values):\n    best = 0\n    for v in values:\n        if v > best:\n            best = v\n"
                    "    return best\n",
        "test_stats.py": "from stats import highest, mean\n\n\ndef test_mean():\n    assert mean([1, 2, 3]) == 2\n\n\n"
                         "def test_mean_of_nothing_is_zero():\n    assert mean([]) == 0\n\n\n"
                         "def test_highest_of_negative_numbers():\n    assert highest([-5, -2, -9]) == -2\n"},
    "two_files": {
        "slug.py": "def slug(title):\n    return title.lower().replace(' ', '_')\n",
        "price.py": "def total(prices, discount=0):\n    return sum(prices) * discount\n",
        "test_shop.py": "from price import total\nfrom slug import slug\n\n\ndef test_slug():\n"
                        "    assert slug('Blue Shoes') == 'blue-shoes'\n\n\ndef test_total():\n"
                        "    assert total([10, 20]) == 30\n    assert total([10, 20], discount=0.5) == 15\n"},
}


class Recorder(OllamaBackend):
    """The real backend, keeping what was asked and the raw answers."""

    def __init__(self, scripted: bool, start_code: bool = False):
        super().__init__()
        self.scripted, self.start_code, self.calls = scripted, start_code, []

    def available(self) -> bool:
        return self.scripted or super().available()

    def list_models(self) -> List[str]:
        return [MODEL] if self.scripted else [m for m in super().list_models() if m == MODEL]

    def details(self) -> Dict[str, Dict[str, Any]]:
        return {MODEL: {"fingerprint": "scripted"}} if self.scripted else super().details()

    def chat(self, messages, model, tools=None, options=None, cancel=None) -> ChatResult:
        call: Dict[str, Any] = {"model": model, "options": options, "prompt": messages, "started_at": time.time()}
        self.calls.append(call)
        # Ollama continues a last message of the assistant. A retry (think: True) may think as usual.
        started = self.start_code and (options or {}).get("think") is None
        call["answer_started"] = started
        if started:
            options = {k: v for k, v in options.items() if k != "quick_tokens"}
            messages = [*messages, {"role": "assistant", "thinking": "\n\n", "content": CODE_START}]
        try:
            result = ChatResult("```python\ndef add(a, b):\n    return a + b\n\n\ndef double(a):\n    return a * 2\n```",
                                completion_tokens=40, duration_s=1) if self.scripted else \
                super().chat(messages, model, tools, options, cancel)
        except Exception as exc:
            call.update(error=str(exc), wall_s=round(time.time() - call["started_at"], 1))
            raise
        call.update(wall_s=round(time.time() - call["started_at"], 1), answer=result.content,
                    thinking_chars=len(result.thinking), prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens, finish_reason=result.finish_reason,
                    prompt_seconds=result.first_token_s, tokens_per_second=round(result.tokens_per_second, 2))
        return result


def commit() -> str:
    """The code that was tested, so that results of different versions are not mixed up."""
    git = ["git", "-C", str(Path(__file__).resolve().parent)]
    return subprocess.run([*git, "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()


def make_project(root: Path, name: str) -> Path:
    folder = root / "projects" / name.replace("_", "-")
    folder.mkdir(parents=True)
    for file, text in {**SCENARIOS[name], ".gitignore": "__pycache__/\n.pytest_cache/\n"}.items():
        (folder / file).write_text(text)
    for args in (["init", "-q", "-b", "main"], ["add", "-A"],
                 ["-c", "user.name=e2e", "-c", "user.email=e2e@localhost", "commit", "-q", "-m", "start"]):
        subprocess.run(["git", "-C", str(folder), *args], check=True)
    return folder


async def one_run(root: Path, scenario: str, backend: Recorder, limit_s: float) -> Dict[str, Any]:
    folder = make_project(root, scenario)
    phone = JarvisNode(root / "phone", name="phone", host="127.0.0.1", port=0, discovery=False, hub=False,
                       runtime=IntelligenceRuntime(root / "phone" / "ai", backends={}))
    gpu = JarvisNode(root / "gpu", name="gpu-pc", host="127.0.0.1", port=0, discovery=False, hub=False,
                     runtime=IntelligenceRuntime(root / "gpu" / "ai", backends={"ollama": backend}))
    for model, known in gpu.runtime.model_details().items():  # this run is itself the check of the model
        gpu.runtime.verified.save(model, known.get("fingerprint"), {"passed": list(KINDS)})
    if backend.scripted:  # nothing is loaded, so a busy computer must not stop the dry run
        gpu.live_status = gpu.mesh.live_status = lambda: {"ram_available_mb": 12000, "running_tasks": 0}
    for n in (phone, gpu):
        await n.start()
    owner = AutoApprover(phone)
    approvals: List[Dict[str, Any]] = []
    try:
        gpu.add_project(str(folder))
        everything = [s.value for s in Scope]
        offer = gpu.create_pair_offer(everything)
        await phone.join(f"127.0.0.1:{gpu.mesh.port}", offer["code"])
        await phone.mesh.wait_connected(gpu.identity.device_id)
        phone.set_scopes(gpu.identity.device_id, everything)
        while gpu.identity.device_id not in phone.mesh.remote_capabilities:
            await asyncio.sleep(0.05)
        calls_before = len(backend.calls)
        work = phone.assistant.start(f"fix the failing tests in {folder.name}")
        stopped = False
        while not work.finished_at:
            if not stopped and time.time() - work.started_at > limit_s:
                stopped = phone.assistant.cancel(work.id) or True
            if stopped and time.time() - work.started_at > limit_s + 30:
                break  # a model that is still writing cannot be interrupted from here
            answered = owner.answer()
            if answered:
                approvals.append({k: answered.get(k) for k in ("approval_id", "tool_name", "risk_level", "origin",
                                                               "payload", "approved")} | {"at": time.time()})
            await asyncio.sleep(0.05)
        finished = work.finished_at or time.time()
        previous, steps = work.started_at, []
        for step in work.steps:
            steps.append({**step, "seconds": round(step["at"] - previous, 2)})
            previous = step["at"]
        calls = backend.calls[calls_before:]
        for call in calls:
            if "answer" in call:
                asked = call["prompt"][-1]["content"]
                name = asked.split("content of '")[1].split("'")[0]
                before = asked.split("```\n", 1)[1].split("\n```", 1)[0]
                call["problem"] = patch_problem(name, before, extract_code(call["answer"]))
        git = ["git", "-C", str(folder)]
        return {"scenario": scenario, "state": "time limit" if stopped else work.state, "reply": work.reply, "branch": work.branch,
                "total_seconds": round(finished - work.started_at, 1), "plan": work.plan,
                "attempts": max((s.get("attempt") or 0 for s in steps), default=0), "steps": steps,
                "schedule": work.schedule, "model_choices": work.models, "model_calls": calls, "approvals": approvals,
                "owner_folder_clean": subprocess.run([*git, "status", "--porcelain"], capture_output=True,
                                                     text=True).stdout == "",
                "fix_diff": subprocess.run([*git, "diff", "main", work.branch], capture_output=True,
                                           text=True).stdout if work.branch else None}
    finally:
        await phone.stop()
        await gpu.stop()


def unload(backend: Recorder, seconds: float = 60) -> None:
    """Every run starts with the model out of memory. Each run has new nodes, which cannot know that Ollama still
    holds the model from the run before: they would count its memory as taken and refuse to use it."""
    backend.unload(MODEL)
    deadline = time.monotonic() + seconds
    while any(m.get("name") == MODEL for m in requests.get(f"{backend.base_url}/api/ps", timeout=5).json()["models"]):
        if time.monotonic() > deadline:
            raise RuntimeError(f"{MODEL} is still in memory")
        time.sleep(0.5)


def wait_for_turn(after_training: bool):
    """The machine lock, once the training stage is over (or at once)."""
    state_file = lab_dir() / "pipeline" / "phase16.json"
    lock = open(lab_dir() / ".heavy.lock", "a+")  # noqa: SIM115 - held until this process ends
    while True:
        fcntl.flock(lock, fcntl.LOCK_EX)  # queues behind the running job
        time.sleep(10 if after_training else 0)  # the pipeline records a stage's end just after the lock is free
        status = json.loads(state_file.read_text()).get("train", {}).get("status") if after_training else "done"
        if status in ("done", "failed"):
            lock.seek(0)
            lock.truncate()
            lock.write(str(os.getpid()))
            lock.flush()
            return lock, status
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(60)


def main() -> None:
    global MODEL
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--only", choices=sorted(SCENARIOS), help="run just this project")
    p.add_argument("--after-training", action="store_true")
    p.add_argument("--scripted", action="store_true")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--think", choices=["default", "on", "off", "code"], default="default",
                   help="whether the model may think before its first patch for a file; code: the thought is already "
                        "finished and the answer already starts with a code block")
    p.add_argument("--limit-minutes", type=float, default=30, help="stop a run that takes longer")
    args = p.parse_args()
    MODEL = args.model
    if args.think in ("on", "off"):
        NEEDS["propose_patch"] = replace(NEEDS["propose_patch"], think=args.think == "on")
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"  # python3 with pytest
    os.environ["JARVIS_MODEL"], os.environ["JARVIS_EMBED_MODEL"] = MODEL, ""
    lock, training = (None, None) if args.scripted else wait_for_turn(args.after_training)
    hw = detect()
    trace: Dict[str, Any] = {
        "scripted": args.scripted, "model": MODEL, "think": args.think, "commit": commit(),
        "training_stage": training, "started_at": time.time(),
        "machine": {"cpu": hw.cpu_model, "ram_available_mb": hw.ram_available_mb, "on_ac_power": hw.on_ac_power},
        "note": "both nodes on one computer; approvals were granted automatically", "runs": []}
    backend = Recorder(args.scripted, start_code=args.think == "code")
    for number in range(args.repeat):
        for scenario in [args.only] if args.only else SCENARIOS:
            with tempfile.TemporaryDirectory(prefix="jarvis-e2e-") as tmp:
                os.environ["XDG_CACHE_HOME"] = f"{tmp}/cache"
                try:
                    if not args.scripted:
                        unload(backend)
                    result = asyncio.run(one_run(Path(tmp), scenario, backend, args.limit_minutes * 60))
                except Exception as exc:  # noqa: BLE001 - a crash is a result too
                    result = {"scenario": scenario, "state": "crashed", "error": repr(exc)}
                trace["runs"].append({"repeat": number + 1, **result})
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(trace, indent=1, ensure_ascii=False, default=str).replace(tmp, "<tmp>")
                                .replace(str(Path.home()), "~"))
            print(scenario, result["state"], result.get("attempts"), result.get("total_seconds"), flush=True)
    if lock is not None:
        lock.close()


if __name__ == "__main__":
    main()
