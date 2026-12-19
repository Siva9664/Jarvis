"""Export a model: (merge LoRA) -> HF safetensors -> GGUF f16 -> quantized GGUF package.

Each stage runs for real and is reported; a stage whose tool is missing reports
the exact missing piece instead of pretending:

1. merge     (transformers + peft)                          -> <run>/merged
2. gguf      (llama.cpp `convert_hf_to_gguf.py`, f16)        -> <pkg>/<name>-F16.gguf
3. quantize  (llama.cpp `llama-quantize`: Q4_K_M, Q5_K_M, Q8_0) -> <pkg>/<name>-<Q>.gguf
4. manifest  (sha256 + size per file, base model, adapter run, dataset, llama.cpp commit)
5. ollama    (optional: `ollama create` from one quantized GGUF)

A package directory is what `intelligence.models.ModelStore.install` accepts.
llama.cpp is found via `$JARVIS_LLAMACPP_DIR`, else the newest pinned checkout
under `~/.local/share/jarvis/toolchain/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_QUANTS = ("Q4_K_M", "Q5_K_M", "Q8_0")
PACKAGE_FORMAT = "jarvis-model-package"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def llama_dir() -> Optional[Path]:
    env = os.getenv("JARVIS_LLAMACPP_DIR")
    if env:
        return Path(env) if (Path(env) / "convert_hf_to_gguf.py").is_file() else None
    root = Path.home() / ".local" / "share" / "jarvis" / "toolchain"
    found = sorted(root.glob("llama.cpp-*/convert_hf_to_gguf.py"))
    return found[-1].parent if found else None


def llama_status() -> Dict[str, Any]:
    d = llama_dir()
    if d is None:
        return {"available": False, "missing": "llama.cpp checkout (set JARVIS_LLAMACPP_DIR)"}
    commit = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    quantize = d / "build" / "bin" / "llama-quantize"
    return {"available": True, "dir": str(d), "commit": commit or None,
            "converter": True, "quantize": quantize.is_file(),
            "server": (d / "build" / "bin" / "llama-server").is_file()}


def merge(run_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads((run_dir / "config.json").read_text())
    out = run_dir / "merged"
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(run_dir / "adapter")).merge_and_unload()
    model = model.to(torch.float16)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(run_dir / "adapter").save_pretrained(out)
    return out


def to_gguf(hf_dir: Path, out_file: Path) -> Dict[str, Any]:
    d = llama_dir()
    if d is None:
        return {"ok": False, "missing": "llama.cpp checkout: set JARVIS_LLAMACPP_DIR to a clone of "
                                        "https://github.com/ggml-org/llama.cpp"}
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(d / "gguf-py"), env.get("PYTHONPATH")]))
    proc = subprocess.run([sys.executable, str(d / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(out_file),
                           "--outtype", "f16"], capture_output=True, text=True, timeout=3600, env=env)
    if proc.returncode != 0 or not out_file.is_file():
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-2000:]}
    return {"ok": True, "path": str(out_file), "bytes": out_file.stat().st_size}


def quantize(f16: Path, out_file: Path, qtype: str, threads: Optional[int] = None) -> Dict[str, Any]:
    d = llama_dir()
    binary = d / "build" / "bin" / "llama-quantize" if d else None
    if binary is None or not binary.is_file():
        return {"ok": False, "missing": "llama-quantize (build llama.cpp: cmake -B build && cmake --build build "
                                        "--target llama-quantize)"}
    cmd = [str(binary), str(f16), str(out_file), qtype] + ([str(threads)] if threads else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0 or not out_file.is_file():
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-2000:]}
    return {"ok": True, "path": str(out_file), "bytes": out_file.stat().st_size}


def write_manifest(pkg: Path, name: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    files: List[Dict[str, Any]] = []
    for f in sorted(pkg.glob("*.gguf")):
        quant = f.stem.rsplit("-", 1)[-1]
        files.append({"file": f.name, "quant": quant, "bytes": f.stat().st_size, "sha256": sha256(f)})
    manifest = {"format": PACKAGE_FORMAT, "format_version": 1, "name": name, "created_at": time.time(),
                "files": files, "metrics": {}, **meta}
    tmp = pkg / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, pkg / "manifest.json")
    return manifest


def record_metrics(pkg: Path, quant: str, metrics: Dict[str, Any]) -> None:
    """Store measured scores with the exact file they were measured on."""
    path = Path(pkg) / "manifest.json"
    manifest = json.loads(path.read_text())
    match = [f for f in manifest["files"] if f["quant"] == quant]
    if not match:
        raise ValueError(f"{pkg} has no {quant} file")
    match[0]["metrics"] = metrics
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, path)


def package(hf_dir: Path, pkg: Path, name: str, meta: Dict[str, Any], quants: Iterable[str] = DEFAULT_QUANTS,
            keep_f16: bool = False) -> Dict[str, Any]:
    pkg.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"package": str(pkg), "llama_cpp": llama_status()}
    f16 = pkg / f"{name}-F16.gguf"
    report["gguf"] = to_gguf(hf_dir, f16)
    if not report["gguf"].get("ok"):
        return report
    report["quantize"] = {}
    for q in quants:
        report["quantize"][q] = quantize(f16, pkg / f"{name}-{q}.gguf", q)
    failed = [q for q, r in report["quantize"].items() if not r.get("ok")]
    report["ok"] = not failed
    if failed:
        report["failed_quants"] = failed
    if keep_f16:  # the unquantized reference for quality comparisons; never part of the package
        f16_dir = pkg.parent.parent / "f16"
        f16_dir.mkdir(exist_ok=True)
        report["f16"] = str(shutil.move(str(f16), f16_dir / f16.name))
    elif any(r.get("ok") for r in report["quantize"].values()):
        f16.unlink()
    meta = {**meta, "llama_cpp_commit": report["llama_cpp"].get("commit")}
    report["manifest"] = write_manifest(pkg, name, meta)
    return report


def export_run(run_dir: Path, quants: Iterable[str] = DEFAULT_QUANTS, name: Optional[str] = None,
               out_root: Optional[Path] = None, ollama_quant: Optional[str] = None,
               keep_f16: bool = False) -> Dict[str, Any]:
    """Fine-tuned run -> merged model -> quantized GGUF package (+ optional Ollama model)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else {}
    if result.get("status") != "completed":
        raise RuntimeError(f"{run_dir.name} has no completed training result (status: {result.get('status')})")
    name = name or f"jarvis-{run_dir.name}".lower()
    merged = merge(run_dir)
    from model_lab import lab_dir

    pkg = Path(out_root or lab_dir() / "packages") / name
    meta = {"kind": "fine_tuned", "base_model": cfg["base_model"], "adapter_run": str(run_dir),
            "dataset": cfg["dataset_dir"], "train_steps": result.get("steps"),
            "val_loss_before": result.get("val_loss_before"), "val_loss_after": result.get("val_loss_after")}
    report = package(merged, pkg, name, meta, quants, keep_f16=keep_f16)
    report["merged"] = {"ok": True, "path": str(merged)}
    if ollama_quant and report.get("manifest"):
        gguf = pkg / f"{name}-{ollama_quant}.gguf"
        report["ollama"] = to_ollama(gguf, name, quantize=None) if gguf.exists() else \
            {"ok": False, "error": f"no {ollama_quant} file"}
    (run_dir / "export.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def export_base(hf_dir: Path, name: str, quants: Iterable[str] = DEFAULT_QUANTS,
                out_root: Optional[Path] = None, keep_f16: bool = False) -> Dict[str, Any]:
    """An unmodified base model -> quantized GGUF package (the baseline a fine-tune is compared with)."""
    from model_lab import lab_dir

    pkg = Path(out_root or lab_dir() / "packages") / name
    return package(Path(hf_dir), pkg, name, {"kind": "base", "base_model": str(hf_dir)}, quants, keep_f16=keep_f16)


def to_ollama(gguf: Path, name: str, quantize: Optional[str], system_prompt: Optional[str] = None) -> Dict[str, Any]:
    if shutil.which("ollama") is None:
        return {"ok": False, "missing": "ollama binary"}
    modelfile = gguf.parent / "Modelfile"
    lines = [f"FROM {gguf}"]
    if system_prompt:
        lines.append(f'SYSTEM """{system_prompt}"""')
    modelfile.write_text("\n".join(lines) + "\n")
    cmd = ["ollama", "create", name, "-f", str(modelfile)] + (["--quantize", quantize] if quantize else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-2000:], "command": " ".join(cmd)}
    return {"ok": True, "ollama_model": name, "quantize": quantize}
