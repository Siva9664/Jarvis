"""The slot for a model of the owner's own making, such as a fine-tuned one (docs/models.md).

    install   verified copy, as a candidate: nothing uses it
    check     the quick check, then the full evaluation, for it and for the model it would replace
    activate  only if it passed, is not worse, and the owner approves with the PIN; undone if it does not answer
    rollback  back to the model before
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent.jarvis_agent.bench import check_possible, empty_memory, quick_bench
from intelligence.models import ModelStoreError, write_package
from intelligence.registry import ModelEntry, RegistryError
from intelligence.runtime import IntelligenceRuntime
from planning.models import params_b
from security.gate import Ask, PolicyGate

EVAL_TOKENS = 2048


class NotReady(RuntimeError):
    """The model may not be activated, and why."""


def install(runtime: IntelligenceRuntime, source: Path, *, name: Optional[str] = None, base: Optional[str] = None) -> ModelEntry:
    """A GGUF file, or a package folder made by `model_lab export`. Copies it; the running model stays."""
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        return runtime.install(source)
    if not source.is_file():
        raise ModelStoreError(f"{source} does not exist")
    name = (name or source.stem.rsplit("-Q", 1)[0]).lower()
    if not name.replace("-", "").replace(".", "").replace("_", "").isalnum() or name.startswith("."):
        raise ModelStoreError("use a name of letters, digits, - . and _")
    with tempfile.TemporaryDirectory(dir=runtime.data_dir) as tmp:
        link = Path(tmp) / source.name
        link.symlink_to(source)
        write_package(link, name, kind="custom", base=base, size_b=params_b(name) or params_b(base or ""))
        return runtime.store.install(Path(tmp))


def reference(runtime: IntelligenceRuntime, candidate: str) -> Optional[str]:
    """The model that does the work now: the owner's choice, else the first of the chat route."""
    route = [str(t) for t in runtime.router.routes.get("chat", []) if str(t) != candidate]
    return route[0] if route else None


def _entry(runtime: IntelligenceRuntime, name: str) -> ModelEntry:
    entry = runtime.registry.get(name)
    if entry is None or entry.backend != "gguf":
        raise NotReady(f"{name} is not installed in the slot for own models")
    return entry


def benchmark_file(dataset: Optional[Path] = None) -> Path:
    from model_lab import lab_dir

    if dataset is not None:
        return Path(dataset)
    found = sorted(p.parent for p in (lab_dir() / "datasets" / "jarvis-seed").glob("v*/test.jsonl"))
    if not found:
        raise NotReady("the questions of the full evaluation are missing; make them with "
                       "`python -m model_lab dataset build` first")
    return found[-1]


def full_evaluation(runtime: IntelligenceRuntime, model: str, dataset: Path, limit: Optional[int] = None,
                    progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, Any]:
    """The held-out questions of the model lab, for one model ("backend:name"). Can take hours on a laptop."""
    from model_lab.__main__ import _benchmark_id
    from model_lab.dataset.build import load_jsonl
    from model_lab.evaluate.harness import backend_generator, evaluate
    from model_lab.pipeline import heavy_lock

    with heavy_lock():
        empty_memory(runtime)
        check_possible(runtime, model)
        kind, _, name = model.partition(":")
        backend = runtime.backends[kind]
        try:
            result = evaluate(load_jsonl(dataset / "test.jsonl"), backend_generator(backend, name, EVAL_TOKENS), limit=limit,
                              progress=progress)
        finally:
            backend.unload(name)
    result = {k: v for k, v in result.items() if k != "items"}
    result.update(benchmark=_benchmark_id(str(dataset), "test", limit), model=model)
    if result["n"] == 0 or result["errors"] == result["n"]:
        raise NotReady("the evaluation gave no usable answers")
    runtime.verified.save_full(model, runtime.model_details()[model].get("fingerprint"), result)
    return result


def check(runtime: IntelligenceRuntime, gate: PolicyGate, name: str, *, dataset: Optional[Path] = None,
          limit: Optional[int] = None, ask: Optional[Ask] = None, say: Callable[[str], None] = print) -> List[str]:
    """Quick check, then the full evaluation where a result is missing. Returns what speaks against activating it."""
    entry = _entry(runtime, name)
    model, questions = f"gguf:{entry.ref}", benchmark_file(dataset)
    say(f"Quick check of {name} ...")
    result = quick_bench(runtime, model, gate, ask=ask)
    say(f"  passed: {', '.join(result['passed']) or 'nothing'}")
    if "chat" not in result["passed"]:
        return problems(runtime, name)  # the long evaluation cannot change that
    from model_lab.__main__ import _benchmark_id

    wanted = _benchmark_id(str(questions), "test", limit)
    for one in [m for m in (model, reference(runtime, model)) if m]:
        if wanted not in runtime.verified.full(one, runtime.model_details().get(one, {}).get("fingerprint")):
            say(f"Full evaluation of {one} ...")
            full_evaluation(runtime, one, questions, limit)
    return problems(runtime, name)


def problems(runtime: IntelligenceRuntime, name: str) -> List[str]:
    """What speaks against activating this model. Empty: only the owner's approval is missing."""
    from model_lab.cycle import regressions

    entry = _entry(runtime, name)
    model, details = f"gguf:{entry.ref}", runtime.model_details()
    if entry.status == "rejected":
        return ["it was rejected before; install it again under another name to give it another try"]
    if not runtime.store.verify(name):
        return ["its file is damaged or was changed"]
    passed = runtime.verified_results().get(model, {}).get("passed")
    if passed is None:
        return ["the quick check has not been run"]
    if "chat" not in passed:
        return ["it did not pass the quick check for questions and refusals"]
    own = runtime.verified.full(model, details.get(model, {}).get("fingerprint"))
    if not own:
        return ["the full evaluation has not been run"]
    now = reference(runtime, model)
    if now is None:
        return []
    theirs = runtime.verified.full(now, details.get(now, {}).get("fingerprint"))
    shared = [b for b in own if b in theirs]
    if not shared:
        return [f"{now}, which it would replace, was not evaluated with the same questions"]
    return [f"worse than {now}: {r}" for r in regressions(own[shared[-1]], theirs[shared[-1]])]


def activate(runtime: IntelligenceRuntime, name: str, approved: Callable[[], bool]) -> Dict[str, Any]:
    """`approved` asks for the owner's decision; it is called only if nothing else speaks against the model."""
    found = problems(runtime, name)
    if found:
        raise NotReady("; ".join(found))
    if not approved():
        raise PermissionError("PIN missing, wrong or locked")
    if runtime.registry.active(runtime.role) is None:  # so that there is something to go back to
        now = reference(runtime, f"gguf:{_entry(runtime, name).ref}")
        if now:
            kind, _, ref = now.partition(":")
            known = next((e for e in runtime.registry.list(runtime.role) if e.ref == ref), None)
            entry = known or runtime.registry.register(ref, kind, ref, role=runtime.role)
            runtime.registry.promote(entry.name, force=True, reason="in use before the first own model")
    return runtime.upgrade(name, force=True)


def model_command(runtime: IntelligenceRuntime, gate: PolicyGate, words: List[str], *, name: Optional[str], base: Optional[str],
                  dataset: Optional[Path], limit: Optional[int], pin: Callable[[], str], ask: Optional[Ask] = None) -> int:
    """`jarvis-node model install FILE | check NAME | activate NAME | rollback | list`"""
    action, target = (words + ["", ""])[:2]
    try:
        if action == "list":
            for e in runtime.registry.list(runtime.role):
                print(f"{e.name}  {e.backend}  {e.status}")
        elif action == "install" and target:
            entry = install(runtime, Path(target), name=name, base=base)
            gate.audit.record("settings", tool="install_model", requester="this device", detail=entry.name)
            print(f"Installed {entry.name} as a candidate. JARVIS does not use it yet. Next: jarvis-node model check {entry.name}")
        elif action == "check" and target:
            found = check(runtime, gate, target, dataset=dataset, limit=limit, ask=ask)
            print("\n".join(["Not ready:", *(f"  {p}" for p in found)]) if found else
                  f"Ready. To use it: jarvis-node model activate {target}")
            return 1 if found else 0
        elif action == "activate" and target:
            done = activate_with_pin(runtime, gate, target, pin)
            print(f"{target} is active." if done["status"] == "upgraded" else
                  f"{target} did not answer ({done['health'].get('error')}). Still in use: {done['active']}.")
            return 0 if done["status"] == "upgraded" else 1
        elif action == "rollback":
            entry = runtime.rollback()
            gate.audit.record("settings", tool="rollback_model", requester="this device", detail=entry.name)
            print(f"Back to {entry.name}.")
        else:
            print("Use: jarvis-node model install FILE | check NAME | activate NAME | rollback | list")
            return 2
    except (NotReady, ModelStoreError, RegistryError, PermissionError, RuntimeError) as exc:
        print(f"Not done: {exc}")
        return 1
    return 0


def activate_with_pin(runtime: IntelligenceRuntime, gate: PolicyGate, name: str, pin: Callable[[], str]) -> Dict[str, Any]:
    outcome = "failed"
    try:
        done = activate(runtime, name, lambda: gate.pin_verifier.verify("local", pin()))
        outcome = done["status"]
        return done
    except (NotReady, PermissionError) as exc:
        outcome = f"refused: {exc}"
        raise
    finally:
        gate.audit.record("settings", tool="activate_model", requester="this device", detail=name, outcome=outcome)
