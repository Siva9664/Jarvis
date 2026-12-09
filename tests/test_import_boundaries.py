"""Agents must not depend on the hub: nothing under agent/ may import backend."""

import ast
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent.parent / "agent"


def _backend_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            if name == "backend" or name.startswith("backend."):
                yield node.lineno, name


def test_agent_does_not_import_backend():
    files = sorted(AGENT_DIR.rglob("*.py"))
    assert files, f"no Python files found under {AGENT_DIR}"
    offenders = [
        f"{path.relative_to(AGENT_DIR.parent)}:{lineno} imports {name}"
        for path in files
        for lineno, name in _backend_imports(path)
    ]
    assert not offenders, "agent/ must not import backend:\n" + "\n".join(offenders)


def test_detector_catches_backend_import(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import os\nfrom backend.app.db import models\nimport backend\n")
    assert [n for _, n in _backend_imports(bad)] == ["backend.app.db", "backend"]
