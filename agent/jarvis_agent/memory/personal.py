"""The device's personal hybrid memory (intelligence.memory.HybridMemoryStore).

Embeddings come from the local embedding model when Ollama serves one
(JARVIS_EMBED_MODEL, default qwen3-embedding:0.6b) and fall back to offline
hashing embeddings otherwise, so memory works with no model installed.
"""

from typing import Optional

from agent.jarvis_agent.core.settings import get_settings
from intelligence.inference.router import build_default_router
from intelligence.memory import FallbackEmbedder, HashingEmbedder, HybridMemoryStore, ModelEmbedder

_store: Optional[HybridMemoryStore] = None


def get_personal_memory() -> HybridMemoryStore:
    global _store
    if _store is None:
        settings = get_settings()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        router = build_default_router(settings.ollama_base_url)
        embedder = FallbackEmbedder(ModelEmbedder(router) if router.routes.get("embed") else None, HashingEmbedder())
        _store = HybridMemoryStore(settings.data_dir / "personal_memory.db", embedder)
    return _store


def reset_personal_memory() -> None:
    global _store
    _store = None
