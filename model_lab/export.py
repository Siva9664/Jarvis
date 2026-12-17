"""Export a trained run: merge LoRA -> HF safetensors -> GGUF -> Ollama model.

Each stage is attempted for real and reported; a stage whose tool is missing
reports the exact missing piece instead of pretending:

1. merge   (transformers + peft)                       -> <run>/merged
2. gguf    (llama.cpp `convert_hf_to_gguf.py`, f16)     -> <run>/model-f16.gguf
           needs $JARVIS_LLAMACPP_DIR (a llama.cpp checkout) and the `gguf` package
3. ollama  (`ollama create --quantize <q>` from the GGUF) -> jarvis-<run name>
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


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


def to_gguf(merged: Path, out_file: Path) -> Dict[str, Any]:
    llama_dir = os.getenv("JARVIS_LLAMACPP_DIR")
    script = Path(llama_dir) / "convert_hf_to_gguf.py" if llama_dir else None
    if not script or not script.exists():
        return {"ok": False, "missing": "llama.cpp checkout: set JARVIS_LLAMACPP_DIR to a clone of "
                                        "https://github.com/ggml-org/llama.cpp (needs only its Python converter)"}
    proc = subprocess.run([sys.executable, str(script), str(merged), "--outfile", str(out_file), "--outtype", "f16"],
                          capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr[-2000:]}
    return {"ok": True, "path": str(out_file), "bytes": out_file.stat().st_size}


def to_ollama(gguf: Path, name: str, quantize: str, system_prompt: str | None = None) -> Dict[str, Any]:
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


def export_run(run_dir: Path, quantize: str = "q4_K_M", name: str | None = None) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    report: Dict[str, Any] = {"run": str(run_dir)}
    merged = merge(run_dir)
    report["merged"] = {"ok": True, "path": str(merged),
                        "bytes": sum(p.stat().st_size for p in merged.rglob("*") if p.is_file())}
    gguf = run_dir / "model-f16.gguf"
    report["gguf"] = to_gguf(merged, gguf)
    if report["gguf"].get("ok"):
        report["ollama"] = to_ollama(gguf, name or f"jarvis-{run_dir.name}".lower(), quantize)
    (run_dir / "export.json").write_text(json.dumps(report, indent=2))
    return report
