"""Continual-training cycle: resource gating, leakage-free datasets, regression detection, failure isolation."""

import tempfile
from pathlib import Path

import pytest

from intelligence.registry import ModelRegistry
from model_lab.cycle import build_cycle_dataset, regressions, run_cycle
from model_lab.dataset.build import load_jsonl, write_jsonl
from model_lab.dataset.generators.seed import generate
from model_lab.dataset.schema import Example, Provenance
from tests.test_runtime import hw


@pytest.fixture
def tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def approved(q, a):
    return Example(messages=[{"role": "system", "content": "You are JARVIS."}, {"role": "user", "content": q},
                             {"role": "assistant", "content": a}], category="assistant", language="en",
                   provenance=Provenance(kind="user_authorized", generator="learning-pipeline@1", license="owner",
                                         consent=True, verified_by="owner-approval"))


@pytest.fixture
def base(tmp):
    exs = generate(per_family=4, seed=7)
    d = tmp / "base"
    d.mkdir()
    write_jsonl(d / "train.jsonl", exs[:-12])
    write_jsonl(d / "val.jsonl", exs[-12:-8])
    write_jsonl(d / "test.jsonl", exs[-8:])
    return d


def on_ac():
    h = hw()
    h.on_ac_power, h.battery_percent = True, 90
    return h


def metrics(pass_rate, tool, math, bench="bench-1"):
    return {"benchmark": bench, "pass_rate": pass_rate, "checks": {"tool_name": tool, "math": math},
            "by_category": {"tool_calling": tool, "reasoning_math": math}}


def write_approved(tmp, n, extra=()):
    path = tmp / "approved.jsonl"
    items = [approved(f"How do I say thanks number {i} to my colleague Arun?", f"Say: thanks a lot, Arun ({i}).")
             for i in range(n)] + list(extra)
    write_jsonl(path, items)
    return path


def registry_with_active(tmp, m):
    reg = ModelRegistry(tmp / "models.db")
    reg.register("current", "ollama", "qwen3:4b", metrics=m)
    reg.promote("current", force=True)
    return reg


def test_cycle_is_deferred_on_battery(tmp, base):
    h = hw()
    h.on_ac_power, h.battery_percent = False, 60
    out = run_cycle(base_dataset=base, approved_file=write_approved(tmp, 30), out_dir=tmp / "c", name="m",
                    hardware=h, registry=ModelRegistry(tmp / "r.db"), train_fn=None, eval_fn=None)
    assert out == {"status": "deferred", "reason": "on battery"}


def test_cycle_skips_without_enough_approved_data(tmp, base):
    out = run_cycle(base_dataset=base, approved_file=write_approved(tmp, 3), out_dir=tmp / "c", name="m",
                    hardware=on_ac(), registry=ModelRegistry(tmp / "r.db"), train_fn=None, eval_fn=None)
    assert out["status"] == "skipped"


def test_benchmark_stays_fixed_and_leaked_items_are_dropped(tmp, base):
    test_item = load_jsonl(base / "test.jsonl")[0]
    leaked = Example(messages=test_item.messages, category=test_item.category, language=test_item.language,
                     tools=test_item.tools, provenance=Provenance(kind="user_authorized", generator="x@1",
                                                                  license="owner", consent=True))
    manifest = build_cycle_dataset(base, [leaked, approved("What's my favourite colour?", "Blue, you told me.")],
                                   tmp / "ds")
    assert manifest["new_added"] == 1 and manifest["dropped_duplicate_or_leak"] == 1
    assert (tmp / "ds" / "test.jsonl").read_bytes() == (base / "test.jsonl").read_bytes()
    train_text = (tmp / "ds" / "train.jsonl").read_text()
    assert "favourite colour" in train_text


def test_failed_training_leaves_the_active_model_untouched(tmp, base):
    reg = registry_with_active(tmp, metrics(0.6, 0.5, 0.7))

    def crash(ds, run):
        raise MemoryError("out of memory")

    out = run_cycle(base_dataset=base, approved_file=write_approved(tmp, 25), out_dir=tmp / "c", name="cand",
                    hardware=on_ac(), registry=reg, train_fn=crash, eval_fn=None)
    assert out["status"] == "failed" and out["stage"] == "train"
    assert reg.active().name == "current" and reg.get("cand") is None


def test_regression_in_one_category_blocks_the_candidate(tmp, base):
    reg = registry_with_active(tmp, metrics(0.60, 0.50, 0.70))
    out = run_cycle(base_dataset=base, approved_file=write_approved(tmp, 25), out_dir=tmp / "c", name="cand",
                    hardware=on_ac(), registry=reg,
                    train_fn=lambda ds, run: {"status": "completed", "ref": "x.gguf"},
                    eval_fn=lambda t: metrics(0.65, 0.80, 0.55))  # better overall, worse at maths
    assert out["status"] == "rejected"
    assert any("math" in r for r in out["regressions"])
    assert reg.get("cand").status == "rejected" and reg.active().name == "current"


def test_improvement_without_regression_becomes_a_candidate(tmp, base):
    reg = registry_with_active(tmp, metrics(0.60, 0.50, 0.70))
    seen = {}

    def train(ds, run):
        seen["train_lines"] = len((ds / "train.jsonl").read_text().splitlines())
        return {"status": "completed", "ref": "x.gguf", "base_model": "Qwen/Qwen3-0.6B"}

    out = run_cycle(base_dataset=base, approved_file=write_approved(tmp, 25), out_dir=tmp / "c", name="cand",
                    hardware=on_ac(), registry=reg, train_fn=train, eval_fn=lambda t: metrics(0.66, 0.70, 0.69))
    assert out["status"] == "candidate" and reg.get("cand").status == "candidate"
    assert out["dataset"]["new_added"] >= 1 and seen["train_lines"] == out["dataset"]["train"]
    assert reg.active().name == "current"  # deployment is a separate, health-checked step


def test_unapproved_or_unconsented_examples_are_ignored(tmp, base):
    bad = Example(messages=approved("q", "a").messages, category="assistant", language="en",
                  provenance=Provenance(kind="user_authorized", generator="x@1", license="owner", consent=False))
    out = run_cycle(base_dataset=base, approved_file=write_approved(tmp, 0, extra=[bad] * 30), out_dir=tmp / "c",
                    name="m", hardware=on_ac(), registry=ModelRegistry(tmp / "r.db"), train_fn=None, eval_fn=None)
    assert out["status"] == "skipped"


def test_results_on_different_benchmarks_are_not_compared():
    assert "not comparable" in regressions(metrics(0.9, 0.9, 0.9, "a"), metrics(0.1, 0.1, 0.1, "b"))[0]
