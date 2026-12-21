"""Local model store: install, verify, discover and remove model packages.

A package is a directory with `manifest.json` (written by `model_lab.export`)
and one or more GGUF files, each with its sha256. Installing copies one chosen
quantization into `<models>/<name>/<file>` through a temporary directory and an
atomic rename, re-verifies the checksum, and registers the model as a
*candidate* in the registry. Installing never changes what the assistant runs:
that only happens through `IntelligenceRuntime.upgrade`, which health-checks
the candidate and rolls back if it fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from intelligence.registry import ModelEntry, ModelRegistry

PACKAGE_FORMAT = "jarvis-model-package"
QUANT_PREFERENCE = ("Q4_K_M", "Q5_K_M", "Q8_0", "F16")


class ModelStoreError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(pkg: Path) -> Dict[str, Any]:
    try:
        manifest = json.loads((Path(pkg) / "manifest.json").read_text())
    except (OSError, ValueError) as exc:
        raise ModelStoreError(f"no readable manifest in {pkg}: {exc}") from exc
    if manifest.get("format") != PACKAGE_FORMAT or not manifest.get("files") or not manifest.get("name"):
        raise ModelStoreError(f"{pkg} is not a {PACKAGE_FORMAT}")
    return manifest


def write_package(file: Path, name: str, *, kind: str, base: Optional[str] = None, sha256: Optional[str] = None,
                  size_b: Optional[float] = None) -> None:
    """Make a single GGUF file installable: a manifest next to it. `sha256`: what it has to be, if that is known."""
    with open(file, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ModelStoreError(f"{file.name} is not a GGUF file")
    quant = file.stem.rsplit("-", 1)[-1].rsplit(".", 1)[-1].upper()
    manifest = {"format": PACKAGE_FORMAT, "format_version": 1, "name": name, "kind": kind, "base_model": base,
                "params_b": size_b, "metrics": {}, "files": [
                    {"file": file.name, "quant": quant if re.fullmatch(r"(?:Q\d\w*|F16|F32|BF16)", quant) else "GGUF",
                     "bytes": file.stat().st_size, "sha256": sha256 or _sha256(file)}]}
    (file.parent / "manifest.json").write_text(json.dumps(manifest, indent=2))


@dataclass
class InstalledModel:
    name: str
    path: str
    quant: str
    bytes: int
    manifest: Dict[str, Any]


class ModelStore:
    def __init__(self, root: Path, registry: ModelRegistry, role: str = "chat"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self.role = role

    @staticmethod
    def _pick(manifest: Dict[str, Any], quant: Optional[str], max_bytes: Optional[int]) -> Dict[str, Any]:
        files = manifest["files"]
        if quant:
            match = [f for f in files if f["quant"].upper() == quant.upper()]
            if not match:
                raise ModelStoreError(f"package has no {quant} file (has {[f['quant'] for f in files]})")
            return match[0]
        ranked = sorted(files, key=lambda f: QUANT_PREFERENCE.index(f["quant"].upper())
                        if f["quant"].upper() in QUANT_PREFERENCE else 99)
        if max_bytes is not None:
            ranked = [f for f in ranked if f["bytes"] <= max_bytes]
        if not ranked:
            raise ModelStoreError("no file in the package fits this device's memory budget")
        return ranked[0]

    def install(self, pkg: Path, quant: Optional[str] = None, max_bytes: Optional[int] = None,
                metrics: Optional[Dict[str, Any]] = None, stock: bool = False) -> ModelEntry:
        """`stock`: the caller knows that it is an unchanged stock model. What the package says about itself does not
        count, because every other model needs the owner's approval before it is used."""
        pkg = Path(pkg)
        manifest = read_manifest(pkg)
        chosen = self._pick(manifest, quant, max_bytes)
        src = pkg / chosen["file"]
        if not src.is_file() or src.stat().st_size != chosen["bytes"]:
            raise ModelStoreError(f"{chosen['file']} is missing or has the wrong size")
        name = f"{manifest['name']}-{chosen['quant'].lower()}"
        final = self.root / name
        tmp = self.root / f".installing-{name}-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            shutil.copy2(src, tmp / chosen["file"])
            if _sha256(tmp / chosen["file"]) != chosen["sha256"]:
                raise ModelStoreError(f"checksum mismatch for {chosen['file']}: refusing to install")
            (tmp / "manifest.json").write_text(json.dumps({**manifest, "installed_file": chosen}, indent=2))
            existing = self.registry.get(name)
            if existing is not None and existing.status == "active" and final.exists():
                raise ModelStoreError(f"{name} is active; switch away before reinstalling it")
            if final.exists():
                shutil.rmtree(final)
            os.replace(tmp, final)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        merged = {**manifest.get("metrics", {}), **chosen.get("metrics", {}), **(metrics or {}), "bytes": chosen["bytes"],
                  "quant": chosen["quant"], "sha256": chosen["sha256"], "kind": "stock" if stock else "custom"}
        return self.registry.register(name, "gguf", str(final / chosen["file"]), metrics=merged,
                                      base=manifest.get("base_model"), role=self.role)

    def verify(self, name: str) -> bool:
        try:
            manifest = json.loads((self.root / name / "manifest.json").read_text())
            f = manifest["installed_file"]
            return _sha256(self.root / name / f["file"]) == f["sha256"]
        except (OSError, ValueError, KeyError):
            return False

    def installed(self) -> List[InstalledModel]:
        out = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            try:
                manifest = json.loads((d / "manifest.json").read_text())
                f = manifest["installed_file"]
            except (OSError, ValueError, KeyError):
                continue
            out.append(InstalledModel(d.name, str(d / f["file"]), f["quant"], f["bytes"], manifest))
        return out

    def uninstall(self, name: str) -> None:
        entry = self.registry.get(name)
        if entry is not None and entry.status == "active":
            raise ModelStoreError(f"{name} is the active model; switch or roll back first")
        shutil.rmtree(self.root / name, ignore_errors=True)
        if entry is not None:
            self.registry.reject(name)
