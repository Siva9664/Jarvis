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
from model_lab.train.config import TrainConfig
from model_lab.train.render import IGNORE, Encoded, encode

logger = logging.getLogger("model_lab.train")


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
    total, count = 0.0, 0
    with torch.no_grad():
        for e in data[:limit]:
            ids, labels, mask = _batch([e], pad_id, torch)
            n = int((labels[:, 1:] != IGNORE).sum())
            if n == 0:
                continue
            total += float(model(input_ids=ids, attention_mask=mask, labels=labels).loss) * n
            count += n
    model.train()
    return total / max(1, count)


def _hardware_ok(cfg: TrainConfig) -> tuple[bool, str]:
    from intelligence.hardware import detect

    hw = detect()
    if cfg.require_ac_power and hw.battery_percent is not None and not hw.on_ac_power:
        return False, "running on battery"
    if hw.max_temp_c is not None and hw.max_temp_c > cfg.max_temp_c:
        return False, f"temperature {hw.max_temp_c:.0f}°C above {cfg.max_temp_c:.0f}°C"
    return True, ""


def train(cfg: TrainConfig) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = Path(cfg.output_dir)
    run.mkdir(parents=True, exist_ok=True)
    cfg.save(run / "config.json")
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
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
    state = {"step": 0, "epoch": 0, "position": 0, "val_loss_before": None, "history": []}

    resumed_from = None
    latest = ckpts.latest_valid()
    if latest is not None:
        state = json.loads((latest / "state.json").read_text())
        set_peft_model_state_dict(model, load_file(str(latest / "adapter_model.safetensors")))
        extra = torch.load(latest / "optimizer.pt", weights_only=False)
        optimizer.load_state_dict(extra["optimizer"])
        scheduler.load_state_dict(extra["scheduler"])
        torch.set_rng_state(extra["torch_rng"])
        random.setstate(extra["py_rng"])
        resumed_from = latest.name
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
    metrics_path = run / "metrics.jsonl"
    started = time.time()
    tokens_seen = 0
    status = "completed"
    model.train()
    try:
        while state["step"] < max_steps:
            order = list(range(len(train_data)))
            random.Random(cfg.seed + state["epoch"]).shuffle(order)
            while state["position"] < len(order) and state["step"] < max_steps:
                accum_loss = 0.0
                for _ in range(cfg.grad_accum):
                    if state["position"] >= len(order):
                        break
                    idx = order[state["position"]:state["position"] + cfg.batch_size]
                    state["position"] += cfg.batch_size
                    batch = [train_data[i] for i in idx]
                    ids, labels, mask = _batch(batch, pad_id, torch)
                    loss = model(input_ids=ids.to(cfg.device), attention_mask=mask.to(cfg.device),
                                 labels=labels.to(cfg.device)).loss / cfg.grad_accum
                    loss.backward()
                    accum_loss += float(loss.detach())
                    tokens_seen += int(mask.sum())
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                state["step"] += 1
                rec = {"step": state["step"], "loss": round(accum_loss, 5), "lr": scheduler.get_last_lr()[0],
                       "elapsed_s": round(time.time() - started, 1)}
                if state["step"] % cfg.eval_every == 0 or state["step"] == max_steps:
                    rec["val_loss"] = round(_eval_loss(model, val_data, pad_id, torch, cfg.max_eval_examples), 5)
                state["history"].append(rec)
                with open(metrics_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                logger.info("step %s loss %.4f%s", rec["step"], rec["loss"],
                            f" val {rec['val_loss']:.4f}" if "val_loss" in rec else "")
                if state["step"] % cfg.save_every == 0:
                    write_ckpt(state["step"])
                if state["step"] % 10 == 0:
                    ok, why = _hardware_ok(cfg)
                    if not ok:
                        stop["flag"] = why
                if stop["flag"]:
                    break
            if stop["flag"]:
                status = f"stopped: {stop['flag']}"
                break
            if state["position"] >= len(order):
                state["epoch"] += 1
                state["position"] = 0
        last = write_ckpt(state["step"])
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)

    val_after = _eval_loss(model, val_data, pad_id, torch, cfg.max_eval_examples)
    adapter_dir = run / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    wall = time.time() - started
    result = {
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
        "first_losses": [h["loss"] for h in state["history"][:5]],
        "last_losses": [h["loss"] for h in state["history"][-5:]],
        "wall_s_this_session": round(wall, 1),
        "tokens_per_s_this_session": round(tokens_seen / wall, 1) if wall else 0,
        "last_checkpoint": str(last),
        "checkpoint_verified": CheckpointManager.verify(last),
        "adapter_dir": str(adapter_dir),
        "threads": torch.get_num_threads(),
        "pid": os.getpid(),
    }
    (run / "result.json").write_text(json.dumps(result, indent=2))
    return result
