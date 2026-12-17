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
  registry list|register|promote|rollback ...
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
    from model_lab.evaluate.harness import backend_generator, evaluate, ollama_generator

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
        result = evaluate(examples, gen, limit=args.limit,
                          progress=lambda n, t: print(f"  {n}/{t}", file=sys.stderr, end="\r"))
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
    _print({k: v for k, v in result.items() if k != "items"} | {"saved": str(path)})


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
    _print(train(cfg))


def cmd_export(args) -> None:
    from model_lab.export import export_run

    _print(export_run(Path(args.run_dir), quants=args.quants.split(","), name=args.name,
                      ollama_quant=args.ollama))


def cmd_export_base(args) -> None:
    from model_lab.export import export_base

    _print(export_base(Path(args.hf_dir), args.name, quants=args.quants.split(",")))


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
    e.set_defaults(fn=cmd_eval)

    t = sub.add_parser("train")
    t.add_argument("config")
    t.set_defaults(fn=cmd_train)

    x = sub.add_parser("export")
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
