"""Training and benchmarking must report what really happened: exit codes, stale files, crashes, instability."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from model_lab.evaluate.harness import evaluate
from model_lab.pipeline import EXIT_BUSY, Pipeline, Stage, check_json
from model_lab.progress import run_status
from model_lab.runlock import AlreadyRunning, RunLock
from model_lab.smoke import check_result
from model_lab.train.config import TrainConfig

GOOD = {"status": "completed", "started_at": 100.0, "checkpoint_verified": True, "val_loss_before": 3.0,
        "val_loss_after": 2.0, "steps": 30, "max_steps": 30}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_LAB_DIR", str(tmp_path / "lab"))
    return tmp_path / "lab"


# --- verdicts ------------------------------------------------------------------------------------

@pytest.mark.parametrize("change,problem", [
    ({"status": "stopped: running on battery"}, "status"),
    ({"started_at": 10.0}, "earlier session"),
    ({"checkpoint_verified": False}, "checkpoint"),
    ({"val_loss_after": 3.1}, "did not improve"),
    ({"val_loss_after": float("nan")}, "did not improve"),
    ({"steps": 12}, "stopped at step"),
])
def test_bad_training_results_are_rejected(change, problem):
    assert check_result(GOOD, since=50)["ok"]
    verdict = check_result({**GOOD, **change}, since=50)
    assert not verdict["ok"] and any(problem in p for p in verdict["problems"])


def test_missing_result_is_not_success():
    assert not check_result({}, since=0)["ok"]


# --- pipeline -------------------------------------------------------------------------------------

def py(code):
    return [sys.executable, "-c", code]


def make(lab, stages, ready=lambda: (True, ""), **kw):
    return Pipeline("t", stages, ready=ready, poll_s=0.01, log=lambda m: None, **kw)


def test_failed_command_is_failed_even_with_a_good_old_artifact(lab, tmp_path):
    art = tmp_path / "result.json"
    art.write_text('{"ok": true}')
    check = check_json(art, lambda d: d["ok"])
    status = make(lab, [Stage("a", py("import sys; sys.exit(3)"), check),
                        Stage("b", py("pass"), check),  # exits 0 but writes nothing: the old file must not count
                        Stage("c", py("pass"), lambda s: {"ok": True}, needs=["a"])]).run()
    assert status == {"a": "failed", "b": "failed", "c": "skipped"}


def test_pipeline_resumes_after_the_last_good_stage(lab, tmp_path):
    count = tmp_path / "count"
    good = Stage("good", py(f"open({str(count)!r}, 'a').write('x')"), lambda s: {"ok": True})
    flag = tmp_path / "flag"
    flaky = Stage("flaky", py(f"import os,sys; sys.exit(0 if os.path.exists({str(flag)!r}) else 1)"),
                  lambda s: {"ok": True}, needs=["good"])
    assert make(lab, [good, flaky]).run() == {"good": "done", "flaky": "failed"}
    flag.write_text("")
    assert make(lab, [good, flaky]).run() == {"good": "done", "flaky": "done"}
    assert count.read_text() == "x"  # finished work is not repeated


def test_heavy_stage_waits_for_power_and_light_stage_does_not(lab):
    stages = [Stage("light", py("pass"), lambda s: {"ok": True}, heavy=False),
              Stage("heavy", py("raise SystemExit('must not run')"), lambda s: {"ok": True}),
              Stage("after", py("pass"), lambda s: {"ok": True})]
    status = make(lab, stages, ready=lambda: (False, "on battery"), max_wait_s=0.05).run()
    assert status == {"light": "done", "heavy": "waiting", "after": "pending"}


def test_stage_interrupted_by_power_loss_is_retried_when_power_returns(lab, tmp_path):
    flag = tmp_path / "flag"
    code = (f"import os,sys; p={str(flag)!r}; e=os.path.exists(p); open(p,'w').close(); sys.exit(0 if e else 1)")
    answers = iter([(True, ""), (False, "on battery"), (False, "on battery"), (True, "")])
    status = make(lab, [Stage("train", py(code), lambda s: {"ok": True})],
                  ready=lambda: next(answers, (True, ""))).run()
    assert status == {"train": "done"}


def test_two_pipelines_cannot_run_at_once(lab):
    p = make(lab, [])
    with RunLock(p.dir / "t.lock"), pytest.raises(AlreadyRunning):
        p.run()


def test_second_heavy_lab_command_exits_busy(lab, tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "test.jsonl").write_text("")
    from model_lab.pipeline import heavy_lock

    with heavy_lock():
        out = subprocess.run([sys.executable, "-m", "model_lab", "eval", "ollama", "x", "--dataset", str(ds)],
                             capture_output=True, text=True)
    assert out.returncode == EXIT_BUSY and "another heavy lab job" in out.stderr


def test_lock_is_released_when_its_owner_is_killed(tmp_path):
    code = (f"import time; from model_lab.runlock import RunLock\nwith RunLock({str(tmp_path / 'l')!r}):\n"
            " print('held', flush=True); time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    with pytest.raises(AlreadyRunning, match=str(proc.pid)):
        RunLock(tmp_path / "l").__enter__()
    proc.kill()
    proc.wait()
    with RunLock(tmp_path / "l"):
        pass


# --- progress ----------------------------------------------------------------------------------------

def test_progress_state_follows_the_process_not_the_files(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "config.json").write_text('{"max_steps": 10}')
    (run / "metrics.jsonl").write_text('{"step": 4, "loss": 2.0}\n')
    assert run_status(run)["state"] == "interrupted"
    with RunLock(run / ".lock"):
        assert run_status(run)["state"] == "running"
        (run / "paused.json").write_text("{}")
        assert run_status(run)["state"] == "paused"
    (run / "result.json").write_text('{"status": "failed: numerical instability"}')
    assert run_status(run)["state"] == "failed: numerical instability"


# --- harness --------------------------------------------------------------------------------------------

def test_backend_errors_never_score_and_are_counted():
    from model_lab.dataset.generators.seed import generate

    exs = [e for e in generate(per_family=2, seed=1) if e.category in ("general", "reasoning_math")][:4]

    def broken(messages, tools):
        raise RuntimeError("cannot reach 42")  # contains text and a number a checker might accept

    out = evaluate(exs, broken)
    assert out["errors"] == len(exs) and out["pass_rate"] == 0.0


def test_invented_tool_calls_and_first_token_latency_are_measured():
    from model_lab.dataset.generators.seed import generate

    exs = [e for e in generate(per_family=2, seed=1) if e.category == "reasoning_math"][:2]
    out = evaluate(exs, lambda m, t: ("", [{"function": {"name": "nope", "arguments": {}}}], 3, 0.25))
    assert out["invented_tool_rate"] == 1.0 and out["median_first_token_s"] == 0.25
    assert sum(out["counts"]["by_language"].values()) == 2


# --- real trainer on a tiny random model (lab environment) -------------------------------------------------

@pytest.fixture
def tiny(tmp_path):
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from model_lab.dataset.generators.seed import generate
    from tests.test_model_lab import _local_tokenizer

    tok = _local_tokenizer("HuggingFaceTB__SmolLM2-135M-Instruct")
    transformers.set_seed(0)
    base = tmp_path / "tiny"
    transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=1024)).save_pretrained(base)
    tok.save_pretrained(base)
    data = tmp_path / "data"
    data.mkdir()
    exs = [e for e in generate(per_family=3, seed=4) if e.category in ("reasoning_math", "general")][:12]
    for split, part in (("train", exs[:-2]), ("val", exs[-2:])):
        (data / f"{split}.jsonl").write_text("".join(json.dumps(e.to_dict(), ensure_ascii=False) + "\n" for e in part))

    def cfg(**kw):
        return TrainConfig(**{**dict(base_model=str(base), dataset_dir=str(data), output_dir=str(tmp_path / "run"),
                                     seq_len=1024, grad_accum=2, warmup_steps=1, max_steps=4, eval_every=1,
                                     save_every=2, lora_r=4, lora_alpha=8, gradient_checkpointing=False, threads=1,
                                     require_ac_power=False, max_temp_c=500, min_ram_mb=0), **kw})
    return cfg


def test_nan_loss_never_reaches_weights_or_success(tiny, monkeypatch):
    import torch

    from model_lab.checkpoints import CheckpointManager
    from model_lab.train import lora

    real = lora._batch
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan")))
    out = lora.train(tiny())
    assert out["status"] == "failed: numerical instability" and out["steps"] == 0 and out["skipped_steps"] == 3
    assert CheckpointManager.verify(Path(out["last_checkpoint"]))
    assert real is lora._batch and out["val_loss_after"] == pytest.approx(out["val_loss_before"], abs=1e-4)


def test_early_stop_ships_the_best_adapter(tiny, monkeypatch):
    from model_lab.train import lora

    losses = iter([5.0, 4.0, 4.5, 4.6, 4.7, 4.0, 4.0])  # before, steps 1-3, last step, reloaded best
    monkeypatch.setattr(lora, "_eval_loss", lambda *a, **k: next(losses))
    out = lora.train(tiny(max_steps=20, early_stop_patience=2))
    assert out["status"] == "completed" and out["early_stopped"] and out["steps"] == 3
    assert out["adapter_step"] == 1 and out["overfitting"]


def test_pause_waits_then_finishes_and_failure_replaces_old_result(tiny, tmp_path, monkeypatch):
    from model_lab.train import lora

    monkeypatch.setattr(lora, "PAUSE_POLL_S", 0.1)
    answers = iter([(True, ""), (False, "running on battery"), (False, "running on battery"), (True, "")])
    monkeypatch.setattr(lora, "_hardware_ok", lambda cfg: next(answers, (True, "")))
    out = lora.train(tiny(max_steps=12, max_pause_minutes=1, eval_every=100))
    assert out["status"] == "completed" and out["steps"] == 12 and out["paused_s"] > 0
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="different experiment.*lora_r"):
        lora.train(tiny(max_steps=12, lora_r=8))
    assert json.loads((run / "result.json").read_text())["status"].startswith("failed")
    assert list((run / "history").glob("result-*.json"))  # the good result is archived, not lost
    with RunLock(run / ".lock"), pytest.raises(AlreadyRunning):
        lora.train(tiny(max_steps=12))


def test_battery_refusal_is_recorded_and_exits_non_zero(tiny, tmp_path, monkeypatch):
    from model_lab import __main__ as cli
    from model_lab.train import lora

    monkeypatch.setenv("JARVIS_LAB_DIR", str(tmp_path / "lab"))
    monkeypatch.setattr(lora, "_hardware_ok", lambda cfg: (False, "running on battery"))
    cfg = tiny()
    path = tmp_path / "cfg.json"
    cfg.save(path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", str(path)])
    assert exc.value.code not in (0, None)
    assert json.loads((tmp_path / "run" / "result.json").read_text())["status"] == "refused"


def test_real_sigkill_then_resume(tiny, tmp_path, monkeypatch):
    """A real process is killed without warning; the next one must continue from its last checkpoint."""
    from model_lab.smoke import crash_and_resume

    monkeypatch.setenv("JARVIS_LAB_DIR", str(tmp_path / "lab"))
    cfg = tiny(max_steps=40, save_every=5, eval_every=100, learning_rate=5e-3)
    path = tmp_path / "cfg.json"
    cfg.save(path)
    started = time.time()
    report = crash_and_resume(path)
    assert report["ok"], report
    assert report["killed_at_step"] > 5 and report["resumed_from"].startswith("step-")
    steps = [json.loads(line)["step"] for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert steps == list(range(1, 41)), "steps after the checkpoint must not be logged twice"
    assert json.loads((tmp_path / "run" / "result.json").read_text())["started_at"] >= started


def test_empty_validation_is_an_error_not_a_zero_loss(tiny):
    from model_lab.train import lora

    cfg = tiny()
    val = Path(cfg.dataset_dir) / "val.jsonl"
    val.write_text("")
    with pytest.raises(RuntimeError, match="no trainable tokens"):
        lora.train(cfg)


def test_auto_batch_keeps_the_effective_batch():
    from model_lab.train.lora import auto_batch

    for ram, params in ((1500, 0.6), (6000, 0.6), (30000, 0.6), (7000, 0.135)):
        b, g = auto_batch(8, 768, params, ram)
        assert b * g == 8 and b >= 1
    assert auto_batch(8, 768, 0.6, 1500)[0] == 1 < auto_batch(8, 768, 0.6, 30000)[0]
