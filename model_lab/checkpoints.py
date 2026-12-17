"""Crash-safe checkpoints: atomic write, SHA-256 manifest, verify before resume.

Layout: <run>/checkpoints/step-000025/{adapter files, optimizer.pt, state.json, MANIFEST.json}

A checkpoint is written to a temporary directory and renamed into place only
after its manifest is complete, so a power cut leaves either the previous
checkpoint or a complete new one — never a half-written one that resume would
trust. `latest_valid()` re-hashes files and skips anything that fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

MANIFEST = "MANIFEST.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class CheckpointManager:
    def __init__(self, run_dir: Path, keep: int = 3):
        self.root = Path(run_dir) / "checkpoints"
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep = keep

    def save(self, step: int, writer: Callable[[Path], None], state: Dict) -> Path:
        final = self.root / f"step-{step:06d}"
        tmp = self.root / f".tmp-step-{step:06d}-{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        writer(tmp)
        (tmp / "state.json").write_text(json.dumps(state, indent=2))
        files = {str(p.relative_to(tmp)): _sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
        (tmp / MANIFEST).write_text(json.dumps({"step": step, "created_at": time.time(), "files": files}, indent=2))
        for p in [tmp / MANIFEST, *tmp.rglob("*")]:
            if p.is_file():
                with open(p, "rb") as fh:
                    os.fsync(fh.fileno())
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        self.prune()
        return final

    def list(self) -> List[Path]:
        return sorted(p for p in self.root.glob("step-*") if p.is_dir())

    @staticmethod
    def verify(ckpt: Path) -> bool:
        try:
            manifest = json.loads((ckpt / MANIFEST).read_text())
            return all((ckpt / rel).is_file() and _sha256(ckpt / rel) == digest
                       for rel, digest in manifest["files"].items())
        except (OSError, ValueError, KeyError):
            return False

    def latest_valid(self) -> Optional[Path]:
        for ckpt in reversed(self.list()):
            if self.verify(ckpt):
                return ckpt
        return None

    def prune(self) -> None:
        ckpts = self.list()
        for old in ckpts[:-self.keep] if self.keep > 0 else []:
            shutil.rmtree(old, ignore_errors=True)
        for tmp in self.root.glob(".tmp-step-*"):
            if tmp.is_dir() and time.time() - tmp.stat().st_mtime > 3600:
                shutil.rmtree(tmp, ignore_errors=True)
