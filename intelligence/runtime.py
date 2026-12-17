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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from intelligence.core import ConversationLog, EngineLimits, IntelligenceEngine
from intelligence.hardware import HardwareProfile, detect
from intelligence.inference.base import InferenceBackend
from intelligence.inference.router import InferenceRouter, ModelTarget
from intelligence.memory import HybridMemoryStore
from intelligence.profiles import Profile, classify, memory_budget_mb
from intelligence.registry import ModelEntry, ModelRegistry

logger = logging.getLogger(__name__)

# Ollama tags per profile, best first, with approximate resident memory (MB, Q4 + KV cache).
MODEL_LADDER: Dict[Profile, List[tuple]] = {
    Profile.PRO: [("qwen3:14b", 10500), ("qwen3:8b", 6200), ("qwen3.5:4b", 3800), ("qwen3:4b", 3300)],
    Profile.EDGE: [("qwen3.5:4b", 3800), ("qwen3:4b", 3300), ("qwen3.5:2b", 2000), ("qwen3:1.7b", 1600)],
    Profile.MOBILE: [("qwen3.5:2b", 2000), ("qwen3:1.7b", 1600), ("qwen3.5:0.8b", 900), ("qwen3:0.6b", 700)],
    Profile.NANO: [("qwen3.5:0.8b", 900), ("qwen3:0.6b", 700)],
}
ALL_SIZES = {tag: mb for ladder in MODEL_LADDER.values() for tag, mb in ladder}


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
        self._lock = threading.Lock()
        self.router = InferenceRouter(self.backends, {})
        self.refresh_routes()

    # --- backends & routes -----------------------------------------------------
    def _default_backends(self, ollama_url: Optional[str]) -> Dict[str, InferenceBackend]:
        from intelligence.inference.llamacpp_inprocess import LlamaCppInProcessBackend
        from intelligence.inference.ollama import OllamaBackend
        from intelligence.inference.openai_compat import OpenAICompatBackend

        backends: Dict[str, InferenceBackend] = {
            "ollama": OllamaBackend(ollama_url or os.getenv("JARVIS_OLLAMA_URL")),
            "gguf": LlamaCppInProcessBackend(self.data_dir / "models"),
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
        ladder = [tag for tag, mb in MODEL_LADDER[self.profile] if mb <= max(budget, 1)]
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

    def refresh_routes(self) -> None:
        with self._lock:
            chat = self.chat_targets()
            self.router.set_route("chat", chat)
            self.router.set_route("tools", chat)
            self.router.set_route("reasoning", chat)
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
