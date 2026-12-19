"""Narrow tools for one registered project on this device.

A requester names a project and a file inside it; it can never give a folder, a command or a path that leaves the
project. `complete_arguments` turns the request into exactly what will happen (real path, real command, diff), and
that is what the policy gate judges and the owner sees.
"""

from __future__ import annotations

import difflib
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

from agent.jarvis_agent.coding.patching import MAX_FILE_CHARS, failure_files, failure_tests
from agent.jarvis_agent.coding.runner import ProjectRunner
from agent.jarvis_agent.coding.workspace import Workspaces

# tool -> the arguments a requester may give
PROJECT_TOOLS: Dict[str, frozenset] = {
    "start_fix": frozenset(),
    "finish_fix": frozenset({"workspace", "keep", "stay"}),
    "run_project_command": frozenset({"purpose", "workspace"}),
    "inspect_project": frozenset(),
    "app_status": frozenset(),
    "read_project_file": frozenset({"path", "workspace"}),
    "write_project_file": frozenset({"path", "content", "expected_sha256", "workspace"}),
}
START_SECONDS = 8  # an app that is still running after this counts as started
_SKIP = {".git", "node_modules", "__pycache__", "venv", ".venv", "build", "dist", "target", ".idea", ".gradle"}
MAX_LISTED = 5000


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _inside(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("missing argument 'path'")
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise ValueError("the path is outside the project")
    if ".git" in path.relative_to(root).parts:
        raise ValueError("the version history may not be touched")
    return path


def _read(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"no file {path.name} in the project")
    if path.stat().st_size > MAX_FILE_CHARS * 4:
        raise ValueError(f"{path.name} is too large")
    with path.open(encoding="utf-8", newline="") as fh:  # keep line endings; not text: refused
        return fh.read()


def complete_arguments(tool: str, args: Dict[str, Any], root: Path, workspaces: Workspaces) -> Dict[str, Any]:
    """What will really be done. Raises ValueError when the request is not acceptable."""
    root = root.resolve()
    unknown = set(args) - PROJECT_TOOLS[tool]
    if unknown:
        raise ValueError(f"'{tool}' does not take {', '.join(sorted(unknown))}")
    if tool == "app_status":
        return {"project_path": str(root)}
    if tool == "start_fix":
        return {"project_path": str(root), "uncommitted": workspaces.check(root)}
    if tool == "finish_fix":
        found = workspaces.get(args.get("workspace"), root)
        return {"project_path": str(root), "workspace": found.id, "branch": found.branch,
                "keep": args.get("keep") is True, "stay": args.get("stay") is True}
    if "workspace" in args:
        root = Path(workspaces.get(args["workspace"], root).path).resolve()
    elif tool == "write_project_file":
        raise ValueError("a project may only be changed on a fix branch")
    if tool == "run_project_command":
        purpose = args.get("purpose", "test")
        command = ProjectRunner(str(root)).command_for(purpose)
        if command is None:
            action = "test" if purpose == "test" else "start"
            raise ValueError(f"could not work out how to {action} this project. Check its scripts or register "
                             "the individual service folders if more than one command matches.")
        return {"command": command, "cwd": str(root), "purpose": purpose}
    if tool == "inspect_project":
        return {"directory_path": str(root)}
    path = _inside(root, args.get("path"))
    if tool == "read_project_file":
        return {"file_path": str(path)}
    content = args.get("content")
    if not isinstance(content, str) or len(content) > MAX_FILE_CHARS * 2:
        raise ValueError("missing or too large 'content'")
    before = _read(path)
    if args.get("expected_sha256") != sha256(before):
        raise ValueError(f"{path.name} has changed since it was read")
    name = path.relative_to(root).as_posix()
    diff = "".join(difflib.unified_diff(before.splitlines(True), content.splitlines(True), name, name))
    return {"file_path": str(path), "content": content, "diff": diff, "expected_sha256": sha256(before)}


def run(tool: str, args: Dict[str, Any], workspaces: Workspaces) -> Dict[str, Any]:
    """Carry out a file tool, with the completed arguments the gate approved."""
    if tool == "start_fix":
        made = workspaces.create(Path(args["project_path"]), approved=args["uncommitted"])
        return {"success": True, "workspace": made.id, "branch": made.branch, "included": made.included}
    if tool == "finish_fix":
        if args["keep"]:
            return {"success": True, **workspaces.keep(args["workspace"], stay=args["stay"])}
        return {"success": True, **workspaces.discard(args["workspace"])}
    if tool == "inspect_project":
        return inspect(Path(args["directory_path"]))
    path = Path(args["file_path"])
    if tool == "read_project_file":
        content = _read(path)
        return {"success": True, "content": content, "sha256": sha256(content)}
    if sha256(_read(path)) != args["expected_sha256"]:  # changed while the owner was deciding
        raise ValueError(f"{path.name} has changed since it was read")
    tmp = path.with_name(path.name + ".jarvis-tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(args["content"])
        tmp.chmod(path.stat().st_mode & 0o777)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    workspaces.patched(path)
    return {"success": sha256(_read(path)) == sha256(args["content"]), "diff": args["diff"]}


def inspect(root: Path) -> Dict[str, Any]:
    """Facts about a project, counted and not guessed."""
    kinds: Counter = Counter()
    files = 0
    pending = [root]
    while pending and files < MAX_LISTED:
        for entry in sorted(pending.pop().iterdir()):
            if entry.is_symlink() or entry.name in _SKIP:
                continue
            if entry.is_dir():
                pending.append(entry)
            else:
                files += 1
                kinds[entry.suffix or entry.name] += 1
    runner = ProjectRunner(str(root))
    readme = next((p for p in sorted(root.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*")) if p.is_file() and not p.is_symlink()),
                  None)
    return {"success": True, "type": runner.detect_project_type().get("type"), "files": files,
            "more_files": bool(pending), "file_types": dict(kinds.most_common(8)),
            "top_level": sorted(p.name + ("/" if p.is_dir() else "") for p in root.iterdir()
                                if p.name not in _SKIP)[:40],
            "test_command": runner.command_for("test"), "run_command": runner.command_for("run"),
            "readme": readme.read_text(encoding="utf-8", errors="replace")[:3000] if readme else ""}


def explain_failure(root: str, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What went wrong, and in which project files, worked out from the output without a model."""
    if result.get("success"):
        return None
    stdout, stderr = result.get("stdout") or "", result.get("stderr") or ""
    output = f"{stdout}\n{stderr}"
    return {"summary": ProjectRunner(root)._extract_error_summary(stdout, stderr)[:4000],
            "files": failure_files(Path(root), output), "tests": failure_tests(Path(root), output)}
