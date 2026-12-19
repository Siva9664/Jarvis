"""`python -m model_lab <command>` — the lab's entry point.

  hw                              detect hardware and print the training plan
  candidates [--verify]           list base-model candidates (verify licence/availability online)
  dataset build [--per-family N] [--extra F.jsonl]  generate + validate + dedupe + split
  distill --teacher MODEL         teacher paraphrases seed inputs; verified outputs kept
  eval ollama MODEL [--limit N]   benchmark an Ollama model on the test split
  eval hf PATH [--adapter DIR]    benchmark a HF model (+ LoRA adapter)       [lab venv]
  train CONFIG.json               LoRA fine-tune, resumable                    [lab venv]
  export RUN_DIR [--quants Q4_K_M,Q5_K_M,Q8_0]  merge adapter -> GGUF package with manifest [lab venv]
  export-base HF_DIR NAME         unmodified base model -> GGUF package (baseline) [lab venv]
  smoke CONFIG.json               train, SIGKILL, resume, verify               [lab venv]
  gate PACKAGE --base A.json --candidate B.json   regression gate; registers a candidate or rejects it
  pipeline [--max-wait-hours H]   the whole experiment, resumable              [lab venv]
  registry list|register|promote|rollback ...

Commands that were asked to do something exit non-zero when it did not happen.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from model_lab import lab_dir


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_hw(args) -> None:
    from model_lab.planner import plan_training

    plan = plan_training()
    _print(plan.to_dict())


def cmd_candidates(args) -> None:
    from model_lab.candidates import CANDIDATES, verify_all

    if args.verify:
        _print(verify_all())
    else:
        _print([c.__dict__ for c in CANDIDATES])


def cmd_dataset(args) -> None:
    from model_lab.dataset.build import build, load_jsonl
    from model_lab.dataset.generators import scenarios, seed, v3

    out = Path(args.out or lab_dir() / "datasets")
    examples = (seed.generate(args.per_family, seed=args.seed)
                + scenarios.generate(args.per_family, seed=args.seed + 10)
                + v3.generate(args.per_family, seed=args.seed + 20))
    for extra in args.extra or []:  # distilled / owner-approved examples: validated like everything else
        examples += load_jsonl(Path(extra))
    manifest = build(examples, out, args.name, args.version)
    _print({k: v for k, v in manifest.items() if k != "sha256"} | {"path": str(out / args.name / args.version)})


def _load_split(dataset: str, split: str):
    from model_lab.dataset.build import load_jsonl

    return load_jsonl(Path(dataset) / f"{split}.jsonl")


# One budget for every backend so results stay comparable (thinking models need the room; others stop early).
DEFAULT_EVAL_TOKENS = 2048


def _save_as(args, data) -> None:
    if getattr(args, "save_as", None):
        path = Path(args.save_as)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _heavy():
    """The machine-wide lock for training and benchmarks; exits with EXIT_BUSY when another one is running."""
    import contextlib

    from model_lab.pipeline import EXIT_BUSY, heavy_lock
    from model_lab.runlock import AlreadyRunning

    @contextlib.contextmanager
    def guard():
        lock = heavy_lock()
        try:
            lock.__enter__()
        except AlreadyRunning as exc:
            print(f"another heavy lab job is running: {exc}", file=sys.stderr)
            raise SystemExit(EXIT_BUSY) from exc
        try:
            yield
        finally:
            lock.__exit__(None, None, None)
    return guard()


def _benchmark_id(dataset: str, split: str, limit: int | None = None) -> str:
    """Results are comparable only with the same split file, harness version and token budget."""
    import hashlib

    from model_lab.evaluate.harness import HARNESS_VERSION

    digest = hashlib.sha256((Path(dataset) / f"{split}.jsonl").read_bytes()).hexdigest()[:12]
    subset = f"/first{limit}" if limit else ""
    return f"{Path(dataset).parent.name}/{Path(dataset).name}/{split}@{digest}{subset}/h{HARNESS_VERSION}"


def _peak_rss_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None
    return None


def cmd_eval(args) -> None:
    with _heavy():
        _eval(args)


def _eval(args) -> None:
    from model_lab.evaluate.harness import backend_generator, evaluate, ollama_generator
    from model_lab.evaluate.sampler import ResourceSampler

    examples = _load_split(args.dataset, args.split)
    server = None
    if args.backend == "ollama":
        budget = args.max_new_tokens or DEFAULT_EVAL_TOKENS
        gen = ollama_generator(args.model, max_tokens=budget)
    elif args.backend == "gguf":
        from intelligence.inference.llamaserver import LlamaServerBackend

        budget = args.max_new_tokens or DEFAULT_EVAL_TOKENS
        server = LlamaServerBackend(threads=args.threads, n_ctx=4096)
        gen = backend_generator(server, args.model, budget)
    else:
        from model_lab.train.hf import hf_generator

        budget = args.max_new_tokens or DEFAULT_EVAL_TOKENS
        gen = hf_generator(args.model, adapter=args.adapter, max_new_tokens=budget)
    started = time.time()
    try:
        with ResourceSampler() as sampler:
            result = evaluate(examples, gen, limit=args.limit,
                              progress=lambda n, t: print(f"  {n}/{t}", file=sys.stderr, end="\r"))
        result["machine"] = sampler.summary()
        if server is not None and server.resident_pid:
            result["peak_rss_mb"] = _peak_rss_mb(server.resident_pid)
    finally:
        if server is not None:
            server.stop()
    if args.backend == "hf":
        import resource

        result["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    model_path = Path(args.model)
    result.update({"model": args.model, "adapter": args.adapter, "backend": args.backend, "dataset": args.dataset,
                   "split": args.split, "benchmark": _benchmark_id(args.dataset, args.split, args.limit),
                   "max_new_tokens": budget, "limit": args.limit, "started_at": started,
                   "wall_s": round(time.time() - started, 1),
                   "model_bytes": model_path.stat().st_size if model_path.is_file() else None})
    out = Path(args.out or lab_dir() / "benchmarks")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.backend}-{model_path.name.replace(':', '_')}{'-' + Path(args.adapter).name if args.adapter else ''}"
    path = out / f"{tag}-{int(started)}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    _save_as(args, {k: v for k, v in result.items() if k != "items"} | {"saved": str(path)})
    _print({k: v for k, v in result.items() if k != "items"} | {"saved": str(path)})
    if result["n"] == 0 or result["errors"] == result["n"]:
        raise SystemExit("benchmark produced no usable answers")


def cmd_distill(args) -> None:
    from model_lab.distill import distill, ollama_teacher

    seeds = _load_split(args.dataset, "train")[: args.limit]
    log: list = []
    out = distill(seeds, ollama_teacher(args.teacher), args.teacher, per_seed=args.per_seed,
                  languages=args.languages.split(","), log=log)
    path = Path(args.out or Path(args.dataset) / f"distilled-{args.teacher.replace(':', '_')}.jsonl")
    from model_lab.dataset.build import write_jsonl

    write_jsonl(path, out)
    (path.with_suffix(".log.jsonl")).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in log))
    _print({"seeds": len(seeds), "accepted": len(out), "attempts": len(log),
            "acceptance_rate": round(len(out) / max(1, len(log)), 3), "saved": str(path)})


def cmd_train(args) -> None:
    from model_lab.train.config import TrainConfig
    from model_lab.train.lora import train

    cfg = TrainConfig.load(Path(args.config))
    with _heavy():
        result = train(cfg)
    _print(result)
    if result.get("status") != "completed":
        raise SystemExit(f"training did not complete: {result.get('status')} {result.get('reason', '')}")


def cmd_smoke(args) -> None:
    from model_lab.smoke import crash_and_resume

    report = crash_and_resume(Path(args.config))  # its trainer processes take the machine lock
    _save_as(args, report)
    _print(report)
    if not report["ok"]:
        raise SystemExit("smoke training failed: " + "; ".join(report["problems"]))


def cmd_gate(args) -> None:
    """Compare a fine-tune with its base on one benchmark, then register it as a candidate or rejected."""
    from model_lab.cycle import regressions
    from model_lab.export import record_metrics
    from model_lab.registry import ModelRegistry

    base, cand = (json.loads(Path(p).read_text()) for p in (args.base_result, args.candidate))
    found = regressions(cand, base)
    gained = round(cand["pass_rate"] - base["pass_rate"], 4)
    metrics = {k: cand.get(k) for k in ("benchmark", "pass_rate", "checks", "by_category", "by_language",
                                        "median_latency_s", "median_first_token_s", "tokens_per_second",
                                        "peak_rss_mb")}
    quant = Path(cand["model"]).stem.rsplit("-", 1)[-1]
    record_metrics(Path(args.package), quant, metrics)
    reg = ModelRegistry(Path(args.db) if args.db else None)
    name = Path(cand["model"]).stem.lower()
    reg.register(name, "gguf", cand["model"], metrics=metrics, base=base["model"])
    if found:
        reg.reject(name)
    report = {"model": name, "verdict": "rejected" if found else "candidate", "regressions": found,
              "pass_rate_base": base["pass_rate"], "pass_rate_candidate": cand["pass_rate"], "gain": gained,
              "note": "never promoted here: a device upgrades through its own health-checked path"}
    _save_as(args, report)
    _print(report)


def cmd_pipeline(args) -> None:
    from model_lab.pipeline import Pipeline, phase16_stages

    configs = Path(__file__).parent / "configs"
    benches = dict(item.split("=", 1) for item in args.bench) if args.bench else {
        "v3": str(lab_dir() / "datasets" / "jarvis-seed" / "v3")}
    missing = [p for p in benches.values() if not (Path(p) / "test.jsonl").is_file()]
    if missing:
        raise SystemExit(f"no test.jsonl in {missing}")
    stages = phase16_stages(Path(args.config or configs / "qwen3-0.6b-v3.json"),
                            Path(args.smoke_config or configs / "smoke-smollm2-135m.json"),
                            {k: Path(v) for k, v in benches.items()})
    status = Pipeline(args.name, stages, max_wait_s=args.max_wait_hours * 3600,
                      log=lambda m: print(m, flush=True)).run()
    _print(status)
    if any(s != "done" for s in status.values()):
        raise SystemExit(1)


def cmd_export(args) -> None:
    from model_lab.export import export_run

    report = export_run(Path(args.run_dir), quants=args.quants.split(","), name=args.name,
                        ollama_quant=args.ollama, keep_f16=args.keep_f16)
    _print(report)
    if not report.get("ok"):
        raise SystemExit("export incomplete")


def cmd_export_base(args) -> None:
    from model_lab.export import export_base

    report = export_base(Path(args.hf_dir), args.name, quants=args.quants.split(","))
    _print(report)
    if not report.get("ok"):
        raise SystemExit("export incomplete")


def cmd_registry(args) -> None:
    from model_lab.registry import ModelRegistry

    reg = ModelRegistry(Path(args.db) if args.db else None)
    if args.action == "list":
        _print([e.to_dict() for e in reg.list()])
    elif args.action == "register":
        _print(reg.register(args.name, args.backend, args.ref, metrics=json.loads(args.metrics or "{}"),
                            base=args.base).to_dict())
    elif args.action == "promote":
        _print(reg.promote(args.name, force=args.force).to_dict())
    elif args.action == "rollback":
        _print(reg.rollback().to_dict())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="model_lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hw").set_defaults(fn=cmd_hw)
    c = sub.add_parser("candidates")
    c.add_argument("--verify", action="store_true")
    c.set_defaults(fn=cmd_candidates)

    d = sub.add_parser("dataset")
    d.add_argument("action", choices=["build"])
    d.add_argument("--per-family", type=int, default=60)
    d.add_argument("--seed", type=int, default=16)
    d.add_argument("--name", default="jarvis-seed")
    d.add_argument("--version", default="v1")
    d.add_argument("--out")
    d.add_argument("--extra", action="append", help="extra examples (jsonl) to validate and include")
    d.set_defaults(fn=cmd_dataset)

    di = sub.add_parser("distill")
    di.add_argument("--teacher", default="qwen3:14b")
    di.add_argument("--dataset", default=str(lab_dir() / "datasets" / "jarvis-seed" / "v1"))
    di.add_argument("--limit", type=int, default=50)
    di.add_argument("--per-seed", type=int, default=1)
    di.add_argument("--languages", default="en,mixed")
    di.add_argument("--out")
    di.set_defaults(fn=cmd_distill)

    e = sub.add_parser("eval")
    e.add_argument("backend", choices=["ollama", "hf", "gguf"])
    e.add_argument("model")
    e.add_argument("--dataset", default=str(lab_dir() / "datasets" / "jarvis-seed" / "v1"))
    e.add_argument("--split", default="test")
    e.add_argument("--adapter")
    e.add_argument("--limit", type=int)
    e.add_argument("--max-new-tokens", type=int, default=None,
                   help="default 2048 for every backend, so results are comparable")
    e.add_argument("--threads", type=int, default=None)
    e.add_argument("--out")
    e.add_argument("--save-as", help="also write the summary to this exact path")
    e.set_defaults(fn=cmd_eval)

    t = sub.add_parser("train")
    t.add_argument("config")
    t.set_defaults(fn=cmd_train)

    sm = sub.add_parser("smoke")
    sm.add_argument("config")
    sm.add_argument("--save-as")
    sm.set_defaults(fn=cmd_smoke)

    g = sub.add_parser("gate")
    g.add_argument("package")
    g.add_argument("--base", dest="base_result", required=True)
    g.add_argument("--candidate", required=True)
    g.add_argument("--save-as")
    g.add_argument("--db")
    g.set_defaults(fn=cmd_gate)

    pl = sub.add_parser("pipeline")
    pl.add_argument("--name", default="phase16")
    pl.add_argument("--config")
    pl.add_argument("--smoke-config")
    pl.add_argument("--bench", action="append", help="NAME=DATASET_DIR (repeatable; default v3)")
    pl.add_argument("--max-wait-hours", type=float, default=12)
    pl.set_defaults(fn=cmd_pipeline)

    x = sub.add_parser("export")
    x.add_argument("--keep-f16", action="store_true", help="keep the unquantized GGUF for quality comparisons")
    x.add_argument("run_dir")
    x.add_argument("--quants", default="Q4_K_M,Q5_K_M,Q8_0")
    x.add_argument("--name")
    x.add_argument("--ollama", help="also create an Ollama model from this quant, e.g. Q4_K_M")
    x.set_defaults(fn=cmd_export)

    xb = sub.add_parser("export-base")
    xb.add_argument("hf_dir")
    xb.add_argument("name")
    xb.add_argument("--quants", default="Q4_K_M,Q5_K_M,Q8_0")
    xb.set_defaults(fn=cmd_export_base)

    r = sub.add_parser("registry")
    r.add_argument("action", choices=["list", "register", "promote", "rollback"])
    r.add_argument("--name")
    r.add_argument("--backend")
    r.add_argument("--ref")
    r.add_argument("--base")
    r.add_argument("--metrics")
    r.add_argument("--force", action="store_true")
    r.add_argument("--db")
    r.set_defaults(fn=cmd_registry)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
