"""
Hub semantic memory: a thin compatibility wrapper over
`intelligence.memory.HybridMemoryStore` (BM25 + embeddings, provenance,
tombstoned deletion). Credential scrubbing lives in `intelligence.memory.scrub`.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import get_config
from intelligence.inference.router import build_default_router
from intelligence.memory import FallbackEmbedder, HashingEmbedder, HybridMemoryStore, ModelEmbedder, scrub_secrets

KIND_FOR_CATEGORY = {"preferences": "preference", "preference": "preference", "project": "project",
                     "procedure": "procedural", "event": "episodic"}


def scrub_sensitive_credentials(text: str) -> str:
    """Strips secrets, passwords and tokens before persisting to long-term memory."""
    return scrub_secrets(text)


class SemanticMemoryStore:
    def __init__(self, db_path: Optional[Path] = None, embedder=None):
        cfg = get_config()
        if embedder is None:
            router = build_default_router(cfg.ollama_url)
            embedder = FallbackEmbedder(ModelEmbedder(router) if router.routes.get("embed") else None,
                                        HashingEmbedder())
        self.store = HybridMemoryStore(db_path or cfg.data_dir / "semantic_memory.db", embedder)

    def add_memory(self, memory_id: str, content: str, category: str = "general", source: str = "user",
                   metadata: Optional[Dict[str, Any]] = None) -> bool:
        kind = KIND_FOR_CATEGORY.get(category, "semantic")
        self.store.add(content, kind=kind, source=source, mem_id=memory_id,
                       provenance={"category": category, **(metadata or {})})
        return True

    def search_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        return [
            {"id": h.id, "content": h.content, "category": h.provenance.get("category", h.kind),
             "source": h.source, "metadata": h.provenance, "relevance_score": h.score}
            for h in self.store.search(query, limit=limit)
        ]

    def delete_memory(self, memory_id: str) -> bool:
        return self.store.delete(memory_id)


_semantic_store = None


def get_semantic_store() -> SemanticMemoryStore:
    global _semantic_store
    if _semantic_store is None:
        _semantic_store = SemanticMemoryStore()
    return _semantic_store
