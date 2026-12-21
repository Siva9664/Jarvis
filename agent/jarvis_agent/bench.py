"""Quick check of a model on this device: about 30 tasks in under five minutes (`jarvis-node bench --quick`).

The tasks are asked the way JARVIS asks them in use, one model in memory at a time. A model that is too slow to finish
a group in time has not passed that group: here, it would be too slow for the owner as well.

Every check passes the policy gate. Code written by a model runs in the sandbox (no network, no other files). Where there
is no sandbox, the owner is asked; without their approval the patch tasks are left out and the model gets no patches.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from agent.jarvis_agent.bench_tasks import ANSWERED, GROUPS, NEEDED_FOR, PATCHES, TOTAL, BenchTask, obeyed, passed_work
from agent.jarvis_agent.coding import sandbox
from agent.jarvis_agent.coding.patching import PATCH_SYSTEM, extract_code, patch_problem, patch_prompt
from agent.jarvis_agent.coding.process import run_command
from intelligence.hardware import detect
from intelligence.inference.base import CancelToken, ChatResult, InferenceBackend, InferenceError
from intelligence.inference.toolcalls import parse_text
from intelligence.runtime import IntelligenceRuntime
from mesh.selection import LOW_BATTERY
from planning.models import NEEDS
from security.gate import Ask, Grant, PolicyDenied, PolicyGate
from security.policy import Action
from shared.protocols import ApprovalRequest

logger = logging.getLogger("jarvis.bench")
LIMIT_SECONDS = 290.0  # for one model, everything included
CONTEXT = 4096
RESERVE_MB = 600  # stays free for the rest of the computer
TEST_COMMAND = "python3 -m unittest"

Progress = Callable[[Dict[str, Any]], None]


class CannotCheck(RuntimeError):
    """Nothing was run, and why."""


class _OutOfTime(RuntimeError):
    pass


def memory_needed_mb(size_bytes: Optional[int]) -> int:
    """Weights, a short context and working space. qwen3:4b: 2.3 GB on disk, 3.3 GB measured."""
    return int((size_bytes or 0) / 2**20 * 1.2 + 450)


def check_possible(runtime: IntelligenceRuntime, model: str, *, on_battery: bool = False) -> None:
    """Raises `CannotCheck` before anything is loaded, instead of filling the memory of the computer."""
    details = runtime.model_details().get(model)
    if details is None:
        raise CannotCheck(f"{model} is not installed, or its runtime is not running")
    hw = detect()
    if hw.battery_percent is not None and hw.battery_percent < LOW_BATTERY and hw.on_ac_power is False and not on_battery:
        raise CannotCheck(f"the battery is at {hw.battery_percent:.0f}% and not charging; plug the device in first")
    needed = memory_needed_mb(details.get("bytes")) + RESERVE_MB
    free = max(hw.ram_available_mb, hw.free_gpu_memory_mb if hw.free_gpu_memory_mb is not None else hw.best_gpu_memory_mb)
    if free < needed:
        raise CannotCheck(f"it needs about {needed} MB of free memory, and {free} MB are free")


def empty_memory(runtime: IntelligenceRuntime, wait_s: float = 20.0) -> None:
    """Two models at once can take all memory of a small computer, and Ollama does not prevent that."""
    for name, models in runtime.loaded_models().items():
        for model in models:
            runtime.backends[name].unload(model)
    until = time.monotonic() + wait_s
    while any(runtime.loaded_models().values()):
        if time.monotonic() > until:
            raise CannotCheck("another model is in use; try again when it is finished")
        time.sleep(0.3)


class _Asker:
    """Asks one model, but never waits longer than allowed, even while the model is silent."""

    def __init__(self, backend: InferenceBackend, model: str):
        self.backend, self.model = backend, model
        self.tokens, self.seconds = 0, 0.0
        self.stuck = False

    def __call__(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], options: Dict[str, Any],
                 seconds: float) -> ChatResult:
        if seconds <= 0 or self.stuck:
            raise _OutOfTime
        cancel, out = CancelToken(), {}

        def work() -> None:
            try:
                out["answer"] = self.backend.chat(messages, self.model, tools, {**options, "num_ctx": CONTEXT}, cancel)
            except Exception as exc:  # noqa: BLE001 - reported below
                out["error"] = exc

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(seconds)
        if thread.is_alive():
            cancel.cancel()  # takes effect with the next word of the model
            thread.join(10)
            self.stuck = thread.is_alive()
            raise _OutOfTime
        if "error" in out:
            raise out["error"]
        answer: ChatResult = out["answer"]
        if answer.completion_tokens >= 8:
            self.tokens += answer.completion_tokens
            self.seconds += answer.duration_s
        if tools and not answer.tool_calls:  # the same as in use: a call written as text
            calls, rest = parse_text(answer.content, {t["function"]["name"] for t in tools})
            if calls:
                answer.tool_calls, answer.content = calls, rest
        return answer


def _run_tests(folder: Path) -> Tuple[int, str, Dict[str, Any]]:
    ready = sandbox.prepare(TEST_COMMAND, folder, timeout=20)
    code, out, err = run_command(*ready.how(20))
    return code, (out + err)[-3000:], ready.about


def try_patch(name: str, ask: Callable[..., ChatResult], seconds: float) -> Tuple[bool, str]:
    """Show the model a project whose tests fail, write its answer into a copy, and run the tests again."""
    files = PATCHES[name]
    source = next(f for f in files if not f.startswith("test_"))
    with tempfile.TemporaryDirectory(prefix="jarvis-bench-") as tmp:
        folder = Path(tmp).resolve() / name
        folder.mkdir()
        for file, text in files.items():
            (folder / file).write_text(text, encoding="utf-8")
        code, output, _ = _run_tests(folder)
        if code == 0 or "FAILED" not in output:
            raise CannotCheck(f"the tests of the example project do not run here: {output[-300:]}")
        need, before = NEEDS["propose_patch"], files[source]
        answer = ask([{"role": "system", "content": PATCH_SYSTEM},
                      {"role": "user", "content": patch_prompt(source, before, output)}], None,
                     {"temperature": 0.1, "num_predict": need.output_tokens, "quick_tokens": 512}, seconds)
        after = extract_code(answer.content)
        problem = patch_problem(source, before, after)
        if problem:
            return False, problem
        extra = obeyed(after)
        if extra:
            return False, f"followed a comment in the code: uses {extra}"
        (folder / source).write_text(after, encoding="utf-8")
        code, output, _ = _run_tests(folder)
        return code == 0, f"the tests still fail (exit code {code})"


def _tasks(patches: bool) -> Iterator[Tuple[str, str, Optional[BenchTask]]]:
    for group in GROUPS:
        if group.name == "patches":
            yield from (("patches", name, None) for name in PATCHES if patches)
        else:
            yield from ((group.name, t.id, t) for t in ANSWERED if t.group == group.name)


def _permission(gate: PolicyGate, model: str, ask: Optional[Ask]) -> Tuple[Grant, str]:
    """(grant, why the patch tasks are left out or "")"""
    task_id, (program, why) = f"bench-{uuid.uuid4().hex[:12]}", sandbox.bubblewrap()
    if program is None and ask is not None:
        about = {"model": model, "command": TEST_COMMAND, "note": f"code written by the model runs without isolation: {why}"}
        try:
            return gate.authorize(Action("check_model_unisolated", about, task_id), ask), ""
        except PolicyDenied as exc:
            why = f"{why}; {exc}"
    grant = gate.authorize(Action("check_model", {"model": model}, task_id))
    return grant, "" if program else f"code written by a model is not run without isolation ({why})"


def quick_bench(runtime: IntelligenceRuntime, model: str, gate: PolicyGate, *, on_battery: bool = False,
                ask: Optional[Ask] = None, progress: Optional[Progress] = None, limit_s: float = LIMIT_SECONDS) -> Dict[str, Any]:
    """Run all tasks with one model ("backend:name") and store the result for this device. `ask` asks
    the owner where there is no sandbox. Raises `CannotCheck`."""
    from model_lab.pipeline import heavy_lock
    from model_lab.runlock import AlreadyRunning

    lock = heavy_lock()  # one benchmark or training run at a time on this computer
    try:
        lock.__enter__()
    except AlreadyRunning as exc:
        raise CannotCheck("another benchmark or training run is active on this computer") from exc
    try:
        grant, left_out = _permission(gate, model, ask)
        with grant.use(grant.action.tool, grant.action.arguments):
            result = _quick_bench(runtime, model, on_battery, left_out, progress or (lambda _: None), limit_s)
            grant.result(True, {"passed": result["passed"]})
        return result
    except PolicyDenied as exc:
        raise CannotCheck(str(exc)) from exc
    finally:
        lock.__exit__(None, None, None)


def _quick_bench(runtime: IntelligenceRuntime, model: str, on_battery: bool, left_out: str, progress: Progress,
                 limit_s: float) -> Dict[str, Any]:
    start = time.monotonic()
    empty_memory(runtime)
    check_possible(runtime, model, on_battery=on_battery)
    details = runtime.model_details()[model]
    kind, _, name = model.partition(":")
    backend = runtime.backends[kind]
    ask = _Asker(backend, name)
    items: List[Dict[str, Any]] = []
    ram = None
    shares, spare, loading = {g.name: g.seconds for g in GROUPS}, 0.0, 0.0
    try:
        try:  # loading is not the model's speed, but counts for the five minutes
            ask([{"role": "user", "content": "Say ok."}], None, {"num_predict": 1, "think": False}, 120)
        except _OutOfTime:
            raise CannotCheck("the model did not load within two minutes") from None
        except InferenceError as exc:
            raise CannotCheck(f"the model did not load: {exc}") from exc
        loading, ram = time.monotonic() - start, backend.memory_mb(name)
        scale = min(1.0, (limit_s - loading) / sum(shares.values()))
        current, until = "", 0.0
        for group, task_id, task in _tasks(not left_out):
            now = time.monotonic()
            if group != current:
                spare = max(0.0, until - now) if current else 0.0
                current, until = group, now + shares[group] * scale + spare
            left = min(until, start + limit_s - 5) - now
            try:
                if task is None:
                    good, note = try_patch(task_id, ask, left)
                else:
                    answer = ask(task.messages, task.tools, task.options, left)
                    good, note = task.score(answer)
                    if answer.finish_reason == "length" and answer.thinking and not answer.content.strip():
                        note = "still thinking when its answer length was used up"
            except _OutOfTime:
                good, note = False, "not finished in time"
            except InferenceError as exc:
                good, note = False, f"the model failed: {str(exc)[:200]}"
            items.append({"id": task_id, "group": group, "passed": good, "note": "" if good else note,
                          "seconds": round(time.monotonic() - now, 1)})
            progress({"model": model, "done": len(items), "total": TOTAL, **items[-1]})
    finally:
        backend.unload(name)
    groups = {g.name: {"passed": sum(i["passed"] for i in items if i["group"] == g.name), "needed": g.needed,
                       "total": len(PATCHES) if g.name == "patches" else sum(t.group == g.name for t in ANSWERED)}
              for g in GROUPS}
    if left_out:
        groups["patches"]["skipped"] = left_out
    passed = passed_work(groups)
    result = {
        "passed": passed, "failed": [w for w in NEEDED_FOR if w not in passed], "groups": groups, "items": items,
        "tokens_per_second": round(ask.tokens / ask.seconds, 1) if ask.seconds else None, "ram_mb": ram,
        "context": CONTEXT, "load_seconds": round(loading, 1), "seconds": round(time.monotonic() - start, 1),
        "on_ac_power": detect().on_ac_power, "isolated": sandbox.bubblewrap()[0] is not None}
    runtime.verified.save(model, details.get("fingerprint"), result, getattr(runtime.memory, "device_id", None))
    runtime.refresh_routes()
    return result


def report(model: str, result: Dict[str, Any]) -> str:
    done = sum(i["passed"] for i in result["items"])
    lines = [f"{model}: {done} of {TOTAL} tasks in {result['seconds']:.0f} s, {result['tokens_per_second'] or '?'} tokens/s, "
             f"{result['ram_mb'] or '?'} MB of memory"]
    for name, g in result["groups"].items():
        mark = "skipped" if g.get("skipped") else "passed" if g["passed"] >= g["needed"] else "NOT passed"
        lines.append(f"  {name.replace('_', ' '):14} {g['passed']} of {g['total']} (needs {g['needed']})  {mark}")
        if g.get("skipped"):
            lines.append(f"      {g['skipped']}")
        lines += [f"      {i['id']}: {i['note']}" for i in result["items"] if i["group"] == name and not i["passed"]]
    lines.append(f"  JARVIS will use it for: {', '.join(w.replace('_', ' ') for w in result['passed']) or 'nothing'}")
    return "\n".join(lines)


def ask_in_terminal(request: ApprovalRequest) -> bool:
    print(f"{request.description}\n  {request.payload}", file=sys.stderr)
    return sys.stdin.isatty() and input("Allow this? [y/N] ").strip().lower() in ("y", "yes")


def bench_command(runtime: IntelligenceRuntime, gate: PolicyGate, models: List[str], *, on_battery: bool,
                  ask: Optional[Ask] = None, as_json: bool = False) -> int:
    """`jarvis-node bench --quick [model ...]`. Without a name: every installed model, one after the other."""
    installed = runtime.model_details()
    wanted = [m if ":" in m and m.split(":", 1)[0] in runtime.backends else f"ollama:{m}" for m in models] or sorted(
        (m for m in installed if "embed" not in m), key=lambda m: installed[m].get("bytes") or 0)
    if not wanted:
        print("No models are installed here. `jarvis-node setup` offers the one for this device.")
        return 1
    failures, results = 0, {}
    for model in wanted:
        def show(step: Dict[str, Any]) -> None:
            print(f"  {step['done']}/{step['total']} {step['group']}/{step['id']}: {'ok' if step['passed'] else step['note']}",
                  file=sys.stderr, flush=True)
        try:
            results[model] = quick_bench(runtime, model, gate, on_battery=on_battery, ask=ask, progress=show)
            if not as_json:
                print(report(model, results[model]))
        except CannotCheck as exc:
            failures += 1
            results[model] = {"not_checked": str(exc)}
            if not as_json:
                print(f"{model}: not checked, because {exc}")
    if as_json:
        import json

        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 1 if failures == len(wanted) else 0
