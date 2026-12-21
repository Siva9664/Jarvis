"""The slot for the owner's own model: never used before it passed, is not worse, and the owner approved."""

import json

import pytest

from agent.jarvis_agent import bench, custom_model
from agent.jarvis_agent.custom_model import NotReady, activate_with_pin, check, install, model_command, problems
from intelligence.inference.base import ChatResult, InferenceError
from intelligence.models import ModelStoreError
from intelligence.runtime import IntelligenceRuntime
from intelligence.verified import KINDS
from security.audit import AuditLog
from security.gate import PolicyGate
from security.pin import HashedPinVerifier, hash_pin
from tests.test_intelligence import FakeBackend
from tests.test_model_setup import Own
from tests.test_model_store import make_package
from tests.test_runtime import hw, mark_checked

STOCK = "ollama:qwen3:4b"


@pytest.fixture
def slot(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_LAB_DIR", str(tmp_path / "lab"))
    monkeypatch.delenv("JARVIS_MODEL", raising=False)
    monkeypatch.setattr(bench, "detect", hw)
    rt = IntelligenceRuntime(tmp_path / "ai", hardware=hw(), verified_only=True, backends={
        "ollama": FakeBackend("ollama", ["qwen3:4b"]), "gguf": Own(tmp_path / "ai" / "models")})
    mark_checked(rt, STOCK)
    rt.gate = PolicyGate(audit=AuditLog(tmp_path / "audit.db"), pin_verifier=HashedPinVerifier(hash_pin("8532")))
    file = tmp_path / "my-tuned-4b-Q4_K_M.gguf"
    file.write_bytes(b"GGUF" + b"weights" * 100)
    rt.file = file
    return rt


def evaluated(rt, model, score, benchmark="b1"):
    rt.verified.save_full(model, rt.model_details()[model].get("fingerprint"),
                          {"benchmark": benchmark, "pass_rate": score, "checks": {"refused": 1.0}, "by_category": {}})


def ready(rt, own=0.8, stock=0.7):
    entry = install(rt, rt.file)
    model = f"gguf:{entry.ref}"
    mark_checked(rt, model)
    evaluated(rt, model, own)
    evaluated(rt, STOCK, stock)
    return entry.name, model


def pin():
    return "8532"


def test_every_step_is_needed_before_it_may_be_activated(slot):
    entry = install(slot, slot.file, base="Qwen/Qwen3-4B")
    name, model = entry.name, f"gguf:{entry.ref}"
    assert entry.status == "candidate" and slot.model_details()[model]["params_b"] == 4.0

    def refused():
        with pytest.raises(NotReady):
            activate_with_pin(slot, slot.gate, name, lambda: pytest.fail("asked for the PIN too early"))
        assert [str(t) for t in slot.router.routes["chat"]] == [STOCK] and model not in slot.usable_models()
        return problems(slot, name)[0]

    assert "quick check has not been run" in refused()
    mark_checked(slot, model, work=["classify", "propose_patch"])
    assert "did not pass the quick check for questions and refusals" in refused()
    mark_checked(slot, model)
    assert "full evaluation has not been run" in refused()
    evaluated(slot, model, 0.6)
    assert "was not evaluated with the same questions" in refused()
    evaluated(slot, STOCK, 0.7)
    assert refused() == f"worse than {STOCK}: pass_rate 0.6 < 0.7"
    evaluated(slot, model, 0.75)
    assert problems(slot, name) == []
    with pytest.raises(PermissionError):
        activate_with_pin(slot, slot.gate, name, lambda: "0000")
    assert slot.registry.active("chat") is None


def test_activation_and_rollback(slot):
    name, model = ready(slot)
    assert activate_with_pin(slot, slot.gate, name, pin)["status"] == "upgraded"
    assert slot.engine().respond("s", "hello").backend == "gguf" and slot.usable_models()[model]["active"]
    assert slot.rollback().name == "qwen3:4b"  # what was in use before, although nobody had ever chosen it
    assert slot.engine().respond("s", "hello").model == "qwen3:4b" and model not in slot.usable_models()
    assert "rejected before" in problems(slot, name)[0]
    assert [e["outcome"] for e in slot.gate.audit.entries(5) if e["tool"] == "activate_model"] == ["upgraded"]


def test_a_model_that_does_not_answer_is_undone(slot):
    name, _ = ready(slot)
    slot.backends["gguf"].script = [InferenceError("cannot load")]
    done = activate_with_pin(slot, slot.gate, name, pin)
    assert done["status"] == "rolled_back" and done["active"] == "qwen3:4b"
    assert slot.engine().respond("s", "hello").model == "qwen3:4b"


def test_a_changed_file_and_a_package_that_calls_itself_stock_are_not_trusted(slot, tmp_path):
    name, model = ready(slot)
    with open(model[5:], "ab") as fh:
        fh.write(b"x")
    assert problems(slot, name) == ["its file is damaged or was changed"]
    pkg = make_package(tmp_path, "sneaky-4b")
    manifest = json.loads((pkg / "manifest.json").read_text())
    (pkg / "manifest.json").write_text(json.dumps({**manifest, "kind": "stock"}))
    entry = install(slot, pkg)
    mark_checked(slot, f"gguf:{entry.ref}")
    assert f"gguf:{entry.ref}" not in slot.usable_models()
    (tmp_path / "notes.gguf").write_text("hello")
    with pytest.raises(ModelStoreError, match="not a GGUF file"):
        install(slot, tmp_path / "notes.gguf")


def test_the_check_runs_the_full_evaluation_for_both_models(slot, tmp_path, monkeypatch, capsys):
    """The real evaluation code with real questions; only the answers are scripted."""
    from model_lab.dataset.build import build
    from model_lab.dataset.generators.seed import generate

    build(generate(12), tmp_path / "lab" / "datasets", "jarvis-seed", "v1")
    monkeypatch.setattr(custom_model, "quick_bench", lambda rt, model, gate, **kw: mark_checked(rt, model) and {"passed": list(KINDS)})
    own = slot.backends["gguf"]
    entry = install(slot, slot.file)
    assert check(slot, slot.gate, entry.name, limit=3) == []
    asked = len(own.calls)
    assert asked == len(slot.backends["ollama"].calls) == 3
    assert check(slot, slot.gate, entry.name, limit=3) == [] and len(own.calls) == asked  # results are kept
    own.script = [ChatResult("")] * 3

    def command(*words, secret="8532"):
        code = model_command(slot, slot.gate, list(words), name=None, base=None, dataset=None, limit=3, pin=lambda: secret)
        return code, capsys.readouterr().out
    assert command("activate", entry.name, secret="1")[0] == 1 and command("list")[1].count("candidate") == 1
    assert command("nonsense")[0] == 2 and "Not done" in command("check", "missing")[1]
