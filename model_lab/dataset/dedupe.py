"""Exact and near-duplicate removal (MinHash over word shingles, pure Python)."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Set, Tuple

from model_lab.dataset.schema import Example

_WORD = re.compile(r"\w+", re.UNICODE)
NUM_PERM = 64
BANDS = 16  # 16 bands x 4 rows: pairs with Jaccard >= ~0.7 collide with high probability


def _normalized(ex: Example) -> str:
    text = " ".join((m.get("content") or "") for m in ex.messages if m.get("role") in ("user", "assistant"))
    return " ".join(_WORD.findall(text.lower()))


def _shingles(text: str, k: int = 3) -> Set[str]:
    words = text.split()
    if len(words) <= k:
        return {text}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _minhash(shingles: Set[str]) -> Tuple[int, ...]:
    sig = []
    for seed in range(NUM_PERM):
        salt = seed.to_bytes(2, "big")
        sig.append(min(int.from_bytes(hashlib.blake2b(salt + s.encode(), digest_size=8).digest(), "big")
                       for s in shingles))
    return tuple(sig)


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def dedupe(examples: List[Example], threshold: float = 0.7) -> Tuple[List[Example], List[Dict[str, str]]]:
    """Keep the first of each exact / near-duplicate cluster. Returns (kept, removed log)."""
    kept: List[Example] = []
    removed: List[Dict[str, str]] = []
    exact: Dict[str, str] = {}
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    shingle_cache: List[Set[str]] = []
    rows = NUM_PERM // BANDS
    for ex in examples:
        norm = _normalized(ex)
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in exact:
            removed.append({"id": ex.id, "duplicate_of": exact[h], "reason": "exact"})
            continue
        sh = _shingles(norm)
        sig = _minhash(sh)
        candidates: Set[int] = set()
        for b in range(BANDS):
            candidates.update(buckets.get((b, sig[b * rows:(b + 1) * rows]), []))
        dup = next((i for i in sorted(candidates) if jaccard(sh, shingle_cache[i]) >= threshold), None)
        if dup is not None:
            removed.append({"id": ex.id, "duplicate_of": kept[dup].id, "reason": "near"})
            continue
        idx = len(kept)
        kept.append(ex)
        shingle_cache.append(sh)
        exact[h] = ex.id
        for b in range(BANDS):
            buckets.setdefault((b, sig[b * rows:(b + 1) * rows]), []).append(idx)
    return kept, removed
