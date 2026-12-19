"""Text embedders for retrieval.

- `ModelEmbedder`: a real embedding model through the inference router
  (default qwen3-embedding:0.6b in Ollama, multilingual incl. Tamil).
- `HashingEmbedder`: deterministic character n-gram feature hashing. Weak
  semantically, but offline, instant and script-agnostic (Tamil works), so
  retrieval keeps working on a device with no embedding model installed.

Each stored vector records which embedder produced it; vectors from
different embedders are never compared.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import List, Protocol

_WORD = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    name: str

    def embed(self, texts: List[str]) -> List[List[float]]:
        ...


def normalise(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().strip()


def _l2(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> List[str]:
        text = normalise(text)
        words = _WORD.findall(text)
        feats = [f"w:{w}" for w in words]
        for w in words:
            padded = f"<{w}>"
            for n in (3, 4):
                feats.extend(f"c{n}:{padded[i:i + n]}" for i in range(max(1, len(padded) - n + 1)))
        return feats

    def embed(self, texts: List[str]) -> List[List[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            out.append(_l2(vec))
        return out


class ModelEmbedder:
    """Embeds through an `InferenceRouter` 'embed' route."""

    def __init__(self, router, model_hint: str = ""):
        self.router = router
        targets = router.routes.get("embed") or []
        self.name = f"model:{model_hint or (targets[0] if targets else 'none')}"

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors, target = self.router.embed(texts)
        self.name = f"model:{target}"
        return [_l2(list(map(float, v))) for v in vectors]


class FallbackEmbedder:
    """Use the model embedder when it is reachable, otherwise hashing.

    The active `name` changes with the embedder actually used, so the store
    keeps vectors from the two apart.
    """

    def __init__(self, primary, fallback: Embedder):
        self.primary = primary
        self.fallback = fallback
        self.name = fallback.name

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self.primary is not None:
            try:
                vecs = self.primary.embed(texts)
                self.name = self.primary.name
                return vecs
            except Exception:  # noqa: BLE001 - degrade to offline embeddings
                pass
        self.name = self.fallback.name
        return self.fallback.embed(texts)
