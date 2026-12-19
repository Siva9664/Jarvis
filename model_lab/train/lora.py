"""Real LoRA fine-tuning (torch + peft), resumable from verified checkpoints.

Runs in the lab environment (`.venv-lab`). Nothing here is simulated: the
returned metrics are measured from the run, and the adapter written at the
end is the one that produced them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import signal
import time
from pathlib import Path
from typing import Any, Dict, List

from model_lab.checkpoints import CheckpointManager
from model_lab.dataset.build import load_jsonl
from model_lab.runlock import RunLock
from model_lab.train.config import TrainConfig
from model_lab.train.render import IGNORE, Encoded, encode

logger = logging.getLogger("model_lab.train")

MAX_BAD_STEPS = 3  # consecutive non-finite steps before the run is declared unstable
PAUSE_POLL_S = 20
# Settings that define what is being trained: a checkpoint from other values must not be resumed.
IDENTITY_FIELDS = ("base_model", "dataset_dir", "seq_len", "batch_size", "grad_accum", "lora_r", "lora_alpha",
                   "target_modules", "seed", "learning_rate", "max_steps", "epochs", "warmup_steps")


def _encode_split(tokenizer, path: Path, seq_len: int) -> tuple[List[Encoded], Dict[str, int]]:
    out: List[Encoded] = []
    stats = {"examples": 0, "skipped": 0, "marker_mask": 0, "truncated": 0, "tokens": 0, "trained_tokens": 0}
    for ex in load_jsonl(path):
        stats["examples"] += 1
        enc = encode(tokenizer, ex, seq_len)
        if enc is None:
            stats["skipped"] += 1
            continue
        stats["marker_mask"] += enc.marker_mask
        stats["truncated"] += enc.truncated
        stats["tokens"] += len(enc.input_ids)
        stats["trained_tokens"] += sum(1 for x in enc.labels if x != IGNORE)
        out.append(enc)
    return out, stats


def _batch(items: List[Encoded], pad_id: int, torch):
    width = max(len(e.input_ids) for e in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    labels = torch.full((len(items), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(items), width), dtype=torch.long)
    for i, e in enumerate(items):
        n = len(e.input_ids)
        ids[i, :n] = torch.tensor(e.input_ids)
        labels[i, :n] = torch.tensor(e.labels)
        mask[i, :n] = 1
    return ids, labels, mask


def _eval_loss(model, data: List[Encoded], pad_id: int, torch, limit: int) -> float:
    model.eval()
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.no_grad():
        for e in data[:limit]:
            ids, labels, mask = _batch([e], pad_id, torch)
            n = int((labels[:, 1:] != IGNORE).sum())
            if n == 0:
                continue
            total += float(model(input_ids=ids.to(device), attention_mask=mask.to(device),
                                 labels=labels.to(device)).loss) * n
            count += n
    model.train()
    if count == 0:  # 0.0 would look like a perfect score
        raise RuntimeError("validation split has no trainable tokens (too long for seq_len, or empty)")
    return total / count


def _hardware_ok(cfg: TrainConfig) -> tuple[bool, str]:
    from intelligence.hardware import detect

    hw = detect()
    if cfg.require_ac_power and hw.battery_percent is not None and not hw.on_ac_power:
        return False, "running on battery"
    if hw.max_temp_c is not None and hw.max_temp_c > cfg.max_temp_c:
        return False, f"temperature {hw.max_temp_c:.0f}°C above {cfg.max_temp_c:.0f}°C"
    if 0 < hw.ram_available_mb < cfg.min_ram_mb:
        return False, f"only {hw.ram_available_mb} MB RAM available"
    return True, ""


def auto_batch(effective: int, seq_len: int, params_b: float, ram_available_mb: int) -> tuple[int, int]:
    """(batch_size, grad_accum) with batch*accum == effective, batch as large as free memory allows.

    Weights take 4 bytes/parameter in fp32; a sequence's activations with gradient checkpointing are
    budgeted at 1.2 GB per 1B parameters per 512 tokens, and 2 GB stays free for the rest of the machine."""
    free = ram_available_mb - 2048 - params_b * 4000
    per_item = max(50.0, 1200 * params_b * seq_len / 512)
    fits = max(1, int(free // per_item))
    batch = max((b for b in range(1, effective + 1) if effective % b == 0 and b <= min(fits, 4)), default=1)
    return batch, effective // batch


def _resolve(cfg: TrainConfig, run: Path) -> TrainConfig:
    """Fill in automatic settings (reusing a previous session's choice) and refuse to mix two experiments."""
    previous = None
    if (run / "checkpoints").is_dir() and any((run / "checkpoints").glob("step-*")):
        previous = TrainConfig.load(run / "config.json")
    if cfg.batch_size == 0:
        if previous is not None and previous.batch_size * previous.grad_accum == cfg.grad_accum:
            cfg.batch_size, cfg.grad_accum = previous.batch_size, previous.grad_accum
        else:
            from intelligence.hardware import detect

            weights = sum(f.stat().st_size for f in Path(cfg.base_model).glob("*.safetensors"))
            params_b = weights / 2 / 1e9  # checkpoints are stored in 16 bit
            cfg.batch_size, cfg.grad_accum = auto_batch(cfg.grad_accum, cfg.seq_len, params_b,
                                                        detect().ram_available_mb)
    if previous is not None:
        changed = [f for f in IDENTITY_FIELDS if getattr(cfg, f) != getattr(previous, f)]
        if changed:
            raise RuntimeError(f"{run} holds checkpoints of a different experiment (changed: {', '.join(changed)}); "
                               "use a new output_dir")
    return cfg


def _archive(path: Path) -> None:
    """Move an earlier session's result aside, so it can never be read as this session's outcome."""
    if path.exists():
        history = path.parent / "history"
        history.mkdir(exist_ok=True)
        path.rename(history / f"{path.stem}-{int(path.stat().st_mtime)}-{os.getpid()}{path.suffix}")


def _truncate_metrics(path: Path, step: int) -> None:
    """Drop lines after the checkpoint being resumed: those steps will run (and be logged) again."""
    if path.exists():
        kept = []
        for line in path.read_text().splitlines():
            try:
                if json.loads(line)["step"] <= step:
                    kept.append(line + "\n")
            except (ValueError, KeyError):
                continue  # a line cut short by a power loss
        path.write_text("".join(kept))


def train(cfg: TrainConfig) -> Dict[str, Any]:
    """Run (or resume) the experiment. The returned dict is also written to result.json, whatever happened."""
    run = Path(cfg.output_dir)
    run.mkdir(parents=True, exist_ok=True)
    with RunLock(run / ".lock"):  # a second trainer on the same run would corrupt its checkpoints
        _archive(run / "result.json")
        started = time.time()
        try:
            result = _train(_resolve(cfg, run), run)
        except Exception as exc:
            _write_result(run, {"status": f"failed: {type(exc).__name__}: {exc}"[:500], "started_at": started})
            raise
        result["started_at"] = started
        result["finished_at"] = time.time()
        _write_result(run, result)
        return result


def _write_result(run: Path, result: Dict[str, Any]) -> None:
    tmp = run / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    os.replace(tmp, run / "result.json")


def _train(cfg: TrainConfig, run: Path) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg.save(run / "config.json")
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if cfg.method != "lora":
        raise RuntimeError(f"training method {cfg.method!r} is not implemented (only 'lora')")
    if cfg.threads:
        torch.set_num_threads(cfg.threads)

    ok, why = _hardware_ok(cfg)
    if not ok:
        return {"status": "refused", "reason": why}

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.dtype]
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype)
    model.to(cfg.device)
    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    targets = [t for t in cfg.target_modules if t in present]
    if not targets:
        raise RuntimeError(f"none of {cfg.target_modules} exist in {cfg.base_model}")
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    trainable, total = model.get_nb_trainable_parameters()

    ds = Path(cfg.dataset_dir)
    train_data, train_stats = _encode_split(tokenizer, ds / "train.jsonl", cfg.seq_len)
    val_data, val_stats = _encode_split(tokenizer, ds / "val.jsonl", cfg.seq_len)
    if not train_data:
        raise RuntimeError("no trainable examples")
    micro_per_epoch = math.ceil(len(train_data) / cfg.batch_size)
    steps_per_epoch = max(1, micro_per_epoch // cfg.grad_accum)
    max_steps = int(cfg.epochs * steps_per_epoch) if cfg.epochs else cfg.max_steps

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        progress = (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ckpts = CheckpointManager(run, keep=cfg.keep_checkpoints)
    fresh = {"step": 0, "epoch": 0, "position": 0, "val_loss_before": None, "history": [],
             "best_val": None, "best_step": 0, "evals_without_gain": 0, "skipped_steps": 0}
    state = dict(fresh)

    resumed_from = None
    latest = ckpts.latest_valid()
    if latest is not None:
        state = {**fresh, **json.loads((latest / "state.json").read_text())}
        set_peft_model_state_dict(model, load_file(str(latest / "adapter_model.safetensors")))
        extra = torch.load(latest / "optimizer.pt", weights_only=False)
        optimizer.load_state_dict(extra["optimizer"])
        scheduler.load_state_dict(extra["scheduler"])
        torch.set_rng_state(extra["torch_rng"])
        random.setstate(extra["py_rng"])
        resumed_from = latest.name
        _truncate_metrics(run / "metrics.jsonl", state["step"])
        logger.info("Resumed from %s (step %s)", latest.name, state["step"])
    else:
        state["val_loss_before"] = _eval_loss(model, val_data, pad_id, torch, cfg.max_eval_examples)

    def write_ckpt(step: int) -> Path:
        def writer(d: Path) -> None:
            model.save_pretrained(d)
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "torch_rng": torch.get_rng_state(), "py_rng": random.getstate()}, d / "optimizer.pt")
        return ckpts.save(step, writer, state)

    stop = {"flag": None}

    def on_signal(signum, _frame):
        stop["flag"] = f"signal {signum}"

    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    early = False
    metrics_path = run / "metrics.jsonl"
    started = time.time()
    tokens_seen = 0
    bad_streak = 0
    paused_s = 0.0
    status = "completed"
    best_dir = run / "best"

    def wait_for_resources(why: str) -> bool:
        """Checkpoint, then wait for the machine to recover. True = carry on training."""
        nonlocal paused_s
        if cfg.max_pause_minutes <= 0:
            return False
        write_ckpt(state["step"])
        logger.warning("Paused at step %s: %s", state["step"], why)
        pause_start = time.time()
        (run / "paused.json").write_text(json.dumps({"since": pause_start, "reason": why, "step": state["step"]}))
        try:
            while not stop["flag"] and time.time() - pause_start < cfg.max_pause_minutes * 60:
                time.sleep(PAUSE_POLL_S)
                if _hardware_ok(cfg)[0]:
                    logger.info("Resumed after %.0f s", time.time() - pause_start)
                    return True
            return False
        finally:
            paused_s += time.time() - pause_start
            (run / "paused.json").unlink(missing_ok=True)
    model.train()
    try:
        while state["step"] < max_steps:
            order = list(range(len(train_data)))
            random.Random(cfg.seed + state["epoch"]).shuffle(order)
            while state["position"] < len(order) and state["step"] < max_steps:
                accum_loss = 0.0
                # The last group of an epoch can be shorter; average over what it really holds.
                group = min(cfg.grad_accum, math.ceil((len(order) - state["position"]) / cfg.batch_size))
                for _ in range(group):
                    idx = order[state["position"]:state["position"] + cfg.batch_size]
                    state["position"] += cfg.batch_size
                    batch = [train_data[i] for i in idx]
                    ids, labels, mask = _batch(batch, pad_id, torch)
                    loss = model(input_ids=ids.to(cfg.device), attention_mask=mask.to(cfg.device),
                                 labels=labels.to(cfg.device)).loss / group
                    loss.backward()
                    accum_loss += float(loss.detach())
                    tokens_seen += int(mask.sum())
                norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if math.isfinite(accum_loss) and math.isfinite(norm):
                    optimizer.step()
                    bad_streak = 0
                else:  # never let NaN/inf gradients reach the weights
                    bad_streak += 1
                    state["skipped_steps"] += 1
                    logger.warning("Non-finite loss or gradient after step %s: update skipped", state["step"])
                optimizer.zero_grad(set_to_none=True)
                if bad_streak:
                    if bad_streak >= MAX_BAD_STEPS:
                        stop["flag"] = "numerical instability"
                        break
                    continue
                scheduler.step()
                state["step"] += 1
                rec = {"step": state["step"], "loss": round(accum_loss, 5), "lr": scheduler.get_last_lr()[0],
                       "elapsed_s": round(time.time() - started, 1)}
                if state["step"] % cfg.eval_every == 0 or state["step"] == max_steps:
                    rec["val_loss"] = round(_eval_loss(model, val_data, pad_id, torch, cfg.max_eval_examples), 5)
                    if state["best_val"] is None or rec["val_loss"] < state["best_val"] - cfg.early_stop_min_delta:
                        state.update(best_val=rec["val_loss"], best_step=state["step"], evals_without_gain=0)
                        model.save_pretrained(best_dir)
                    else:
                        state["evals_without_gain"] += 1
                state["history"].append(rec)
                with open(metrics_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                logger.info("step %s loss %.4f%s", rec["step"], rec["loss"],
                            f" val {rec['val_loss']:.4f}" if "val_loss" in rec else "")
                if state["step"] % cfg.save_every == 0:
                    write_ckpt(state["step"])
                if state["step"] % 10 == 0:
                    ok, why = _hardware_ok(cfg)
                    if not ok and not wait_for_resources(why):
                        stop["flag"] = stop["flag"] or why
                if cfg.early_stop_patience and state["evals_without_gain"] >= cfg.early_stop_patience:
                    early = True
                    break
                if stop["flag"]:
                    break
            if early:
                break
            if stop["flag"]:
                kind = "failed" if stop["flag"] == "numerical instability" else "stopped"
                status = f"{kind}: {stop['flag']}"
                break
            if state["position"] >= len(order):
                state["epoch"] += 1
                state["position"] = 0
        last = write_ckpt(state["step"])
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)

    val_last = _eval_loss(model, val_data, pad_id, torch, cfg.max_eval_examples)
    adapter_step, val_after = state["step"], val_last
    best_file = best_dir / "adapter_model.safetensors"
    if state["best_val"] is not None and best_file.is_file() and state["best_val"] < val_last:
        # The last weights are overfitted compared with an earlier evaluation: ship the better ones.
        set_peft_model_state_dict(model, load_file(str(best_file)))
        adapter_step, val_after = state["best_step"], _eval_loss(model, val_data, pad_id, torch, cfg.max_eval_examples)
    adapter_dir = run / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    wall = time.time() - started
    train_wall = max(1e-9, wall - paused_s)
    return {
        "status": status,
        "base_model": cfg.base_model,
        "resumed_from": resumed_from,
        "steps": state["step"],
        "max_steps": max_steps,
        "epochs_completed": state["epoch"],
        "trainable_params": trainable,
        "total_params": total,
        "train_examples": train_stats,
        "val_examples": val_stats,
        "val_loss_before": state["val_loss_before"],
        "val_loss_after": round(val_after, 5),
        "val_loss_last_step": round(val_last, 5),
        "adapter_step": adapter_step,
        "early_stopped": early,
        "overfitting": state["best_val"] is not None and val_last > state["best_val"] + cfg.early_stop_min_delta,
        "skipped_steps": state["skipped_steps"],
        "batch_size": cfg.batch_size,
        "grad_accum": cfg.grad_accum,
        "paused_s": round(paused_s, 1),
        "first_losses": [h["loss"] for h in state["history"][:5]],
        "last_losses": [h["loss"] for h in state["history"][-5:]],
        "wall_s_this_session": round(wall, 1),
        "tokens_per_s_this_session": round(tokens_seen / train_wall, 1),
        "last_checkpoint": str(last),
        "checkpoint_verified": CheckpointManager.verify(last),
        "adapter_dir": str(adapter_dir),
        "threads": torch.get_num_threads(),
        "pid": os.getpid(),
    }
