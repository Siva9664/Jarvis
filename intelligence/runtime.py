"""IntelligenceRuntime: the one way any JARVIS process gets a model, memory and an engine.

Used by the device agent / CLI, the peer mesh node, the optional hub, and the
desktop / Android app bridges. Each device runs its own model; nothing here
needs another device or the internet.

Model choice, in order:
1. the registry's active model for the role (set by promotion / switch / rollback),
2. the best installed model for this hardware profile (`MODEL_LADDER`),
3. smaller installed models as fallbacks (never larger: a bigger model will not
   rescue a timeout).
`JARVIS_MODEL` still pins the first choice for operators who want that.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from intelligence.core import ConversationLog, EngineLimits, IntelligenceEngine
from intelligence.hardware import HardwareProfile, detect
from intelligence.inference.base import InferenceBackend, InferenceError
from intelligence.inference.router import InferenceRouter, ModelTarget
from intelligence.memory import HybridMemoryStore
from intelligence.profiles import Profile, classify, memory_budget_mb
from intelligence.registry import ModelEntry, ModelRegistry, RegistryError

logger = logging.getLogger(__name__)

# Ollama tags per profile, best first, with approximate resident memory (MB, Q4 + KV cache).
MODEL_LADDER: Dict[Profile, List[tuple]] = {
    Profile.PRO: [("qwen3:14b", 10500), ("qwen3:8b", 6200), ("qwen3.5:4b", 3800), ("qwen3:4b", 3300)],
    Profile.EDGE: [("qwen3.5:4b", 3800), ("qwen3:4b", 3300), ("qwen3.5:2b", 2000), ("qwen3:1.7b", 1600)],
    Profile.MOBILE: [("qwen3.5:2b", 2000), ("qwen3:1.7b", 1600), ("qwen3.5:0.8b", 900), ("qwen3:0.6b", 700)],
    Profile.NANO: [("qwen3.5:0.8b", 900), ("qwen3:0.6b", 700)],
}
ALL_SIZES = {tag: mb for ladder in MODEL_LADDER.values() for tag, mb in ladder}
# Which measured eval check decides each task route (model_lab.evaluate.harness check names).
TASK_CHECKS = {"tools": "tool_name", "reasoning": "math_correct"}
HEALTH_PROMPT = [{"role": "user", "content": "Reply with the single word: ready"}]


def _model_size(tag: str) -> int:
    return ALL_SIZES.get(tag, 99_999)


class IntelligenceRuntime:
    def __init__(
        self,
        data_dir: Path,
        *,
        role: str = "chat",
        hardware: Optional[HardwareProfile] = None,
        backends: Optional[Dict[str, InferenceBackend]] = None,
        registry: Optional[ModelRegistry] = None,
        memory: Optional[HybridMemoryStore] = None,
        device_id: Optional[str] = None,
        ollama_url: Optional[str] = None,
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.role = role
        self.hardware = hardware or detect()
        self.profile = classify(self.hardware)
        self.registry = registry or ModelRegistry(self.data_dir / "models.db")
        self.backends = backends if backends is not None else self._default_backends(ollama_url)
        self.memory = memory or HybridMemoryStore(self.data_dir / "memory.db", device_id=device_id)
        self.history = ConversationLog(self.data_dir / "conversations.db")
        from intelligence.learning import LearningPipeline

        self.learning = LearningPipeline(self.data_dir / "learning.db", self.memory)
        from intelligence.models import ModelStore

        self.store = ModelStore(self.data_dir / "models", self.registry, role=role)
        self._lock = threading.Lock()
        self.router = InferenceRouter(self.backends, {})
        self.refresh_routes()

    # --- backends & routes -----------------------------------------------------
    def _default_backends(self, ollama_url: Optional[str]) -> Dict[str, InferenceBackend]:
        from intelligence.inference.llamacpp_inprocess import LlamaCppInProcessBackend
        from intelligence.inference.llamaserver import LlamaServerBackend
        from intelligence.inference.ollama import OllamaBackend
        from intelligence.inference.openai_compat import OpenAICompatBackend

        in_process = LlamaCppInProcessBackend(self.data_dir / "models")
        backends: Dict[str, InferenceBackend] = {
            "ollama": OllamaBackend(ollama_url or os.getenv("JARVIS_OLLAMA_URL")),
            # GGUF: in-process binding when installed, else a managed llama-server subprocess
            "gguf": in_process if in_process.available() else LlamaServerBackend(self.data_dir / "models"),
        }
        if os.getenv("JARVIS_LLAMACPP_URL"):
            backends["llamacpp"] = OpenAICompatBackend(os.environ["JARVIS_LLAMACPP_URL"])
        return backends

    def _installed(self, backend: str) -> List[str]:
        b = self.backends.get(backend)
        try:
            return b.list_models() if b is not None and b.available() else []
        except Exception:  # noqa: BLE001 - an offline backend just contributes nothing
            return []

    def loaded_models(self) -> Dict[str, List[str]]:
        """{backend: models in its memory now}. A backend that cannot tell is left out."""
        found = {name: b.loaded_models() for name, b in self.backends.items()}
        return {name: models for name, models in found.items() if models is not None}

    def chat_targets(self) -> List[ModelTarget]:
        targets: List[ModelTarget] = []
        pinned = os.getenv("JARVIS_MODEL")
        active = self.registry.active(self.role)
        if active is not None:
            targets.append(ModelTarget(active.backend, active.ref))
        if pinned:
            targets.append(ModelTarget("ollama", pinned))
        installed = set(self._installed("ollama"))
        budget = memory_budget_mb(self.hardware, self.profile)
        loaded = self.loaded_models().get("ollama", [])  # these already have their memory
        ladder = [tag for tag, mb in MODEL_LADDER[self.profile] if mb <= max(budget, 1) or tag in loaded]
        ladder += [tag for p in (Profile.MOBILE, Profile.NANO) for tag, _ in MODEL_LADDER[p] if tag not in ladder]
        for tag in ladder:
            if tag in installed or not installed:  # unknown inventory (offline Ollama): keep the plan
                targets.append(ModelTarget("ollama", tag))
        for path in self._installed("gguf"):
            targets.append(ModelTarget("gguf", path))
        seen, ordered = set(), []
        for t in targets:
            if (t.backend, t.model) not in seen:
                seen.add((t.backend, t.model))
                ordered.append(t)
        if ordered and ordered[0].backend == "ollama":
            first = _model_size(ordered[0].model)
            # fallbacks are never larger than the first choice
            ordered = [ordered[0]] + [t for t in ordered[1:] if t.backend != "ollama" or _model_size(t.model) <= first]
        return ordered

    def task_targets(self, task: str, chat: List[ModelTarget]) -> List[ModelTarget]:
        """Task-aware order: a registered model that measured better than the active one on the same
        benchmark for this task's skill leads that task's route. Unmeasured models never jump ahead."""
        check = TASK_CHECKS.get(task)
        active = self.registry.active(self.role)
        if check is None or active is None:
            return chat
        bench = active.metrics.get("benchmark")
        base_score = (active.metrics.get("checks") or {}).get(check)
        best = None
        for entry in self.registry.list(self.role):
            if entry.status in ("rejected",) or entry.name == active.name or entry.metrics.get("benchmark") != bench:
                continue
            score = (entry.metrics.get("checks") or {}).get(check)
            if score is None or (base_score is not None and score <= base_score):
                continue
            if best is None or score > best[0]:
                best = (score, entry)
        if best is None:
            return chat
        lead = ModelTarget(best[1].backend, best[1].ref)
        return [lead] + [t for t in chat if (t.backend, t.model) != (lead.backend, lead.model)]

    def refresh_routes(self) -> None:
        with self._lock:
            chat = self.chat_targets()
            self.router.set_route("chat", chat)
            self.router.set_route("tools", self.task_targets("tools", chat))
            self.router.set_route("reasoning", self.task_targets("reasoning", chat))
            self.router.set_route("embed", [ModelTarget("ollama", os.getenv("JARVIS_EMBED_MODEL",
                                                                             "qwen3-embedding:0.6b"))])
            self.router.invalidate()

    # --- model management -----------------------------------------------------
    def switch_model(self, name: str, backend: str = "ollama", ref: Optional[str] = None) -> ModelEntry:
        """Owner-initiated switch: registers if needed and activates (forced: the owner chose it)."""
        entry = self.registry.get(name) or self.registry.register(name, backend, ref or name, role=self.role)
        entry = self.registry.promote(name, force=True, reason="owner switch")
        self.refresh_routes()
        return entry

    def rollback(self) -> ModelEntry:
        entry = self.registry.rollback(self.role)
        self.refresh_routes()
        return entry

    # --- install / upgrade ------------------------------------------------------
    def install(self, package_dir: Path, quant: Optional[str] = None) -> ModelEntry:
        """Verify and install a model package as a candidate. Never changes the running model."""
        budget = memory_budget_mb(self.hardware, self.profile)
        return self.store.install(Path(package_dir), quant=quant, max_bytes=None if quant else budget * 1024 * 1024)

    def health_check(self, entry: ModelEntry, timeout_s: float = 120.0) -> Dict[str, Any]:
        backend = self.backends.get(entry.backend)
        if backend is None or not backend.available():
            return {"ok": False, "error": f"backend {entry.backend} unavailable"}
        try:
            res = backend.chat(HEALTH_PROMPT, entry.ref, options={"temperature": 0, "num_predict": 64})
        except Exception as exc:  # noqa: BLE001 - any failure fails the check
            return {"ok": False, "error": str(exc)[:300]}
        ok = bool(res.content.strip()) and res.duration_s <= timeout_s
        return {"ok": ok, "reply": res.content[:80], "duration_s": round(res.duration_s, 2),
                **({} if ok else {"error": "empty reply or too slow"})}

    def upgrade(self, name: str, force: bool = False) -> Dict[str, Any]:
        """Promote a candidate (score-gated unless forced), health-check it live, and roll back to the
        previous model if the check fails. The assistant keeps a working model either way."""
        entry = self.registry.get(name)
        if entry is None:
            raise RegistryError(f"unknown model {name}")
        previous = self.registry.active(self.role)
        promoted = self.registry.promote(name, force=force, reason="upgrade")
        check = self.health_check(promoted)
        if check["ok"]:
            self.refresh_routes()
            return {"status": "upgraded", "active": name, "previous": previous.name if previous else None,
                    "health": check}
        if previous is not None:
            self.registry.rollback(self.role, reason=f"health check failed: {check.get('error')}")
        else:
            self.registry.demote(name)
        self.refresh_routes()
        active = self.registry.active(self.role)
        return {"status": "rolled_back", "active": active.name if active else None, "rejected": name,
                "health": check}

    def discover(self) -> Dict[str, Any]:
        return {"packages": [m.__dict__ | {"manifest": None} for m in self.store.installed()],
                "ollama": self._installed("ollama"),
                "registered": [e.to_dict() for e in self.registry.list(self.role)]}

    def resources(self) -> Dict[str, Any]:
        hw = detect()
        return {"ram_available_mb": hw.ram_available_mb, "ram_total_mb": hw.ram_total_mb,
                "max_temp_c": hw.max_temp_c, "battery_percent": hw.battery_percent, "on_ac_power": hw.on_ac_power,
                "disk_free_gb": hw.disk_free_gb, "memory_budget_mb": memory_budget_mb(hw, classify(hw))}

    def usable_models(self) -> Dict[str, Dict[str, Any]]:
        """Models that can answer now, in route order, with what is known about running them here."""
        out = {}
        for target in self.router.candidates("chat"):
            entry = next((e for e in self.registry.list(self.role) if e.ref == target.model), None)
            benchmark = entry.metrics if entry is not None else {}
            seen = self.router.measured.get(str(target), {})
            stats = {"ram_mb": benchmark.get("ram_mb") or ALL_SIZES.get(target.model),
                     "tokens_per_second": seen.get("tokens_per_second") or benchmark.get("tokens_per_second"),
                     "idle_seconds": round(time.time() - seen["used_at"], 1) if "used_at" in seen else None}
            out[str(target)] = {k: v for k, v in stats.items() if v is not None}
        return out

    def generate(self, messages: List[Dict[str, str]], model: Optional[str] = None,
                 think: Optional[bool] = None, release: int = 0, **options: Any) -> str:
        """Text for one step of a plan: no tools, no memory, no history. `think` None: the backend's default.
        `release`: take the model out of memory afterwards, because another one is needed next."""
        if think is not None:
            options["think"] = think
        try:
            res = self.router.chat(messages, options={"temperature": 0.1, "num_ctx": 16384, "num_predict": 4096,
                                                      **options}, only=model)
        finally:
            backend, _, name = (model or "").partition(":")
            if release and backend in self.backends:
                self.backends[backend].unload(name)
        if res.finish_reason == "length":
            raise InferenceError("the model used up its answer length while thinking" if len(res.thinking) > len(res.content)
                                 else "the answer was cut off; the file is too long for this model")
        return res.content

    # --- engine ---------------------------------------------------------------
    def engine(self, *, tools=None, authorize: Optional[Callable] = None, device_context: str = "",
               limits: Optional[EngineLimits] = None, history=None, memory=None) -> IntelligenceEngine:
        kwargs: Dict[str, Any] = {"router": self.router, "history": history or self.history,
                                  "memory": self.memory if memory is None else memory,
                                  "device_context": device_context}
        if tools is not None:
            kwargs["tools"] = tools
        if authorize is not None:
            kwargs["authorize"] = authorize
        if limits is not None:
            kwargs["limits"] = limits
        return IntelligenceEngine(**kwargs)

    def status(self) -> Dict[str, Any]:
        active = self.registry.active(self.role)
        return {
            "profile": self.profile.value,
            "memory_budget_mb": memory_budget_mb(self.hardware, self.profile),
            "active_model": active.to_dict() if active else None,
            "routes": {k: [str(t) for t in v] for k, v in self.router.routes.items()},
            "backends": {name: b.available() for name, b in self.backends.items()},
            "hardware": self.hardware.to_dict(),
        }


_runtimes: Dict[str, IntelligenceRuntime] = {}
_runtimes_lock = threading.Lock()


def get_device_runtime(data_dir: Path, **kwargs) -> IntelligenceRuntime:
    """One runtime per data directory per process (CLI, agent daemon, mesh node share it)."""
    key = str(Path(data_dir).resolve())
    with _runtimes_lock:
        if key not in _runtimes:
            _runtimes[key] = IntelligenceRuntime(Path(data_dir) / "intelligence", **kwargs)
        return _runtimes[key]
