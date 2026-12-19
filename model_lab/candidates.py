"""Base-model candidates for JARVIS, with licence and availability facts.

The table records what the Hugging Face API reported on `VERIFIED_ON`;
`verify_all()` re-checks it online (licence, gating, parameter count,
architecture). Selection between candidates is made from measured benchmark
results (`python -m model_lab eval ...`), not from this table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

VERIFIED_ON = "2026-12-17"
OPEN_LICENSES = {"apache-2.0", "mit"}


@dataclass(frozen=True)
class Candidate:
    hf_id: str
    params_b: float
    license: str
    gated: bool
    arch: str
    ollama_tag: Optional[str] = None  # tag in the Ollama library, if one exists
    multimodal: bool = False
    notes: str = ""

    @property
    def trainable_here_without_approval(self) -> bool:
        """Open licence and not gated: can be downloaded and fine-tuned without accepting extra terms."""
        return self.license in OPEN_LICENSES and not self.gated


CANDIDATES: List[Candidate] = [
    Candidate("Qwen/Qwen3.5-0.8B", 0.873, "apache-2.0", False, "Qwen3_5ForConditionalGeneration", "qwen3.5:0.8b",
              multimodal=True, notes="Smallest Qwen3.5; vision+text checkpoint; phone tier."),
    Candidate("Qwen/Qwen3.5-2B", 2.27, "apache-2.0", False, "Qwen3_5ForConditionalGeneration", "qwen3.5:2b",
              multimodal=True, notes="Laptop / high-end phone tier."),
    Candidate("Qwen/Qwen3.5-4B", 4.66, "apache-2.0", False, "Qwen3_5ForConditionalGeneration", "qwen3.5:4b",
              multimodal=True, notes="GPU-PC tier; needs >=12 GB VRAM for LoRA in bf16."),
    Candidate("Qwen/Qwen3-0.6B", 0.752, "apache-2.0", False, "Qwen3ForCausalLM", "qwen3:0.6b",
              notes="Text-only; native tool-call template; CPU-trainable."),
    Candidate("Qwen/Qwen3-1.7B", 2.03, "apache-2.0", False, "Qwen3ForCausalLM", "qwen3:1.7b"),
    Candidate("Qwen/Qwen3-4B-Instruct-2507", 4.02, "apache-2.0", False, "Qwen3ForCausalLM", "qwen3:4b",
              notes="Current local default (qwen3:4b in Ollama)."),
    Candidate("HuggingFaceTB/SmolLM2-135M-Instruct", 0.135, "apache-2.0", False, "LlamaForCausalLM",
              "smollm2:135m", notes="English-only; pipeline smoke tests."),
    Candidate("HuggingFaceTB/SmolLM2-360M-Instruct", 0.362, "apache-2.0", False, "LlamaForCausalLM", "smollm2:360m",
              notes="English-only."),
    Candidate("HuggingFaceTB/SmolLM3-3B", 3.08, "apache-2.0", False, "SmolLM3ForCausalLM",
              notes="No Tamil in its declared languages."),
    Candidate("ibm-granite/granite-4.0-350m", 0.352, "apache-2.0", False, "GraniteMoeHybridForCausalLM"),
    Candidate("ibm-granite/granite-4.0-1b", 1.63, "apache-2.0", False, "GraniteMoeHybridForCausalLM"),
    Candidate("microsoft/Phi-4-mini-instruct", 3.84, "mit", False, "Phi3ForCausalLM", "phi4-mini"),
    Candidate("google/gemma-3-270m-it", 0.268, "gemma", True, "Gemma3ForCausalLM", "gemma3:270m",
              notes="Gated: owner must accept the Gemma licence on Hugging Face and provide a token."),
    Candidate("google/gemma-3-1b-it", 1.0, "gemma", True, "Gemma3ForCausalLM", "gemma3:1b", notes="Gated."),
    Candidate("google/gemma-3n-E2B-it", 5.44, "gemma", True, "Gemma3nForConditionalGeneration", "gemma3n:e2b",
              multimodal=True, notes="Gated; designed for on-device (2B effective)."),
    Candidate("meta-llama/Llama-3.2-1B-Instruct", 1.24, "llama3.2", True, "LlamaForCausalLM", "llama3.2:1b",
              notes="Gated; no Tamil in declared languages."),
]


def by_id(hf_id: str) -> Optional[Candidate]:
    return next((c for c in CANDIDATES if c.hf_id == hf_id), None)


def verify(hf_id: str, timeout: float = 15.0) -> Dict[str, Any]:
    """Ask the Hugging Face API for the live facts about one model."""
    import requests

    resp = requests.get(f"https://huggingface.co/api/models/{hf_id}", timeout=timeout)
    if resp.status_code != 200:
        return {"hf_id": hf_id, "available": False, "status": resp.status_code}
    d = resp.json()
    card = d.get("cardData") or {}
    total = (d.get("safetensors") or {}).get("total")
    return {
        "hf_id": hf_id,
        "available": True,
        "license": card.get("license"),
        "gated": bool(d.get("gated")),
        "params_b": round(total / 1e9, 3) if total else None,
        "arch": ((d.get("config") or {}).get("architectures") or [None])[0],
        "languages": card.get("language"),
    }


def verify_all() -> List[Dict[str, Any]]:
    out = []
    for c in CANDIDATES:
        try:
            live = verify(c.hf_id)
        except Exception as exc:  # noqa: BLE001 - offline is a normal state
            live = {"hf_id": c.hf_id, "available": None, "error": str(exc)}
        live["matches_table"] = live.get("license") == c.license and live.get("gated") == c.gated \
            if live.get("available") else None
        out.append(live)
    return out
