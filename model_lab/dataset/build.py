"""Dataset build: validate -> dedupe -> split -> versioned files + manifest.

Splits are assigned by hashing each example's `group` (or id), so variants of
one template never straddle train and test, and rebuilding with more data
keeps existing examples in the split they were in.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from model_lab.dataset.dedupe import dedupe
from model_lab.dataset.schema import SCHEMA_VERSION, Example
from model_lab.dataset.validate import validate

SPLITS = (("train", 0.90), ("val", 0.05), ("test", 0.05))


def split_of(ex: Example, splits=SPLITS) -> str:
    key = ex.group or ex.id
    x = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in splits:
        acc += frac
        if x <= acc:
            return name
    return splits[-1][0]


def load_jsonl(path: Path) -> List[Example]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(Example.from_dict(json.loads(line)))
    return out


def write_jsonl(path: Path, examples: Iterable[Example]) -> str:
    h = hashlib.sha256()
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            line = json.dumps(ex.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            fh.write(line)
            h.update(line.encode())
    return h.hexdigest()


# Example sources whose `needs_review` items may be trained on before a human review.
# Template text is authored and simple; teacher paraphrases can drift in meaning (seen
# with Tamil), so they wait for a native speaker's review.
UNREVIEWED_OK = {"synthetic_template", "authored"}


def build(examples: List[Example], out_dir: Path, name: str, version: str,
          unreviewed_ok: frozenset = frozenset(UNREVIEWED_OK)) -> Dict:
    accepted: List[Example] = []
    rejected: List[Tuple[str, List[str]]] = []
    for ex in examples:
        if ex.provenance.needs_review and ex.provenance.kind not in unreviewed_ok:
            rejected.append((ex.id, [f"awaiting human review ({ex.provenance.kind})"]))
            continue
        rep = validate(ex)
        if rep.ok:
            accepted.append(ex)
        else:
            rejected.append((ex.id, rep.errors))
    kept, dupes = dedupe(accepted)
    by_split: Dict[str, List[Example]] = {s: [] for s, _ in SPLITS}
    for ex in kept:
        by_split[split_of(ex)].append(ex)

    target = Path(out_dir) / name / version
    target.mkdir(parents=True, exist_ok=True)
    hashes = {s: write_jsonl(target / f"{s}.jsonl", exs) for s, exs in by_split.items()}
    with open(target / "rejected.jsonl", "w", encoding="utf-8") as fh:
        for ex_id, errors in rejected:
            fh.write(json.dumps({"id": ex_id, "errors": errors}, ensure_ascii=False) + "\n")
    manifest = {
        "name": name,
        "version": version,
        "schema_version": SCHEMA_VERSION,
        "built_at": time.time(),
        "input": len(examples),
        "rejected": len(rejected),
        "duplicates": len(dupes),
        "kept": len(kept),
        "splits": {s: len(exs) for s, exs in by_split.items()},
        "sha256": hashes,
        "by_category": dict(Counter(ex.category for ex in kept)),
        "by_language": dict(Counter(ex.language for ex in kept)),
        "by_source": dict(Counter(f"{ex.provenance.kind}:{ex.provenance.generator}" for ex in kept)),
        "needs_review": sum(1 for ex in kept if ex.provenance.needs_review),
        "rejection_reasons": dict(Counter(e.split(":")[0] if e.startswith("message") is False else
                                          e.split(": ", 1)[-1] for _, errs in rejected for e in errs)),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest
