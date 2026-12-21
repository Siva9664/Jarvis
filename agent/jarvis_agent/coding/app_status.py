"""Is a project's application running here, on which port, and since when? Looks only; it starts and stops nothing.

A program counts as the project's application when its folder is inside the project and one of these holds:

    JARVIS started it
    it is the project's own start command
    it listens on a port

Anything else that runs in the folder (a shell, an editor, a test run) is only counted, never reported as the
application. Programs of other users and programs inside containers cannot be seen.
"""

from __future__ import annotations

import re
import shlex
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import psutil

from agent.jarvis_agent.coding.runner import ProjectRunner
from intelligence.memory.scrub import scrub_secrets

MAX_COMMAND = 200
_NOT_APPS = {"bash", "sh", "zsh", "fish", "dash", "tmux", "screen", "ssh", "git", "code", "code-oss", "codium", "cursor",
             "electron", "vim", "nvim", "emacs", "nano", "less", "pycharm", "idea", "java-language-server", "pylsp",
             "pyright-langserver", "tsserver", "gopls", "rust-analyzer", "dolphin", "nautilus", "konsole", "kitty",
             "alacritty", "gnome-terminal-server", "bwrap", "systemd-run"}
_FRONTEND = re.compile(r"\b(?:vite|next|react-scripts|webpack|ng|nuxt|astro|parcel)\b", re.I)
_BACKEND = re.compile(r"\b(?:uvicorn|gunicorn|hypercorn|flask|fastapi|runserver|celery|nodemon|express|rails|puma)\b", re.I)
PARTS = {"backend": {"backend", "server", "api"}, "frontend": {"frontend", "client", "web", "ui", "dashboard"}}


def _inside(path: str, root: Path) -> bool:
    folder = Path(path)
    return folder == root or root in folder.parents


def _part(folder: str, command: str) -> Optional[str]:
    """Whether this is the project's backend or frontend, if that can be told."""
    words = {w.lower() for w in Path(folder).parts}
    for part, names in PARTS.items():
        if words & names:
            return part
    return "frontend" if _FRONTEND.search(command) else "backend" if _BACKEND.search(command) else None


def _same_command(run: Optional[str], line: List[str]) -> bool:
    """`python3 main.py` also when it runs as python main.py or /usr/bin/python3.12 main.py."""
    if not run or not line:
        return False
    wanted, seen = shlex.split(run), [Path(line[0]).name, *line[1:]]
    return re.sub(r"[\d.]+$", "", wanted[0]) == re.sub(r"[\d.]+$", "", seen[0]) and [
        Path(a).name for a in seen[1:len(wanted)]] == [Path(a).name for a in wanted[1:]]


def _ports(proc: psutil.Process) -> List[int]:
    try:
        ask = getattr(proc, "net_connections", None) or proc.connections  # renamed in psutil 6
        return sorted({c.laddr.port for c in ask(kind="inet") if c.status == psutil.CONN_LISTEN})
    except (psutil.Error, OSError):
        return []


def app_status(roots: Iterable[Path], others: Iterable[Path] = (), started: Iterable[int] = ()) -> Dict[str, Any]:
    """`roots`: the project, then the copies of it on fix branches. `others`: projects inside it that count as their
    own. `started`: process ids JARVIS started."""
    roots, others, started = [Path(r).resolve() for r in roots], [Path(o).resolve() for o in others], set(started)
    for pid in list(started):  # what JARVIS started is a sandbox with the application inside
        try:
            started |= {child.pid for child in psutil.Process(pid).children(recursive=True)}
        except psutil.Error:
            continue
    run = {root: ProjectRunner(str(root)).command_for("run") for root in roots}
    found: Dict[int, Dict[str, Any]] = {}
    for proc in psutil.process_iter(["pid", "ppid", "name"]):
        try:
            cwd, line, since = proc.cwd(), proc.cmdline(), proc.create_time()
        except (psutil.Error, OSError):
            continue
        root = next((r for r in roots if cwd and _inside(cwd, r)), None)
        if root is None or not line or any(_inside(cwd, o) for o in others):
            continue
        found[proc.pid] = {
            "pid": proc.pid, "parent": proc.info["ppid"], "line": line, "since": since, "ports": _ports(proc),
            "folder": Path(cwd).relative_to(root).as_posix(), "fix_branch": root != roots[0],
            "own": proc.pid in started or _same_command(run[root], line),
            "tool": Path(line[0]).name in _NOT_APPS or (proc.info["name"] or "") in _NOT_APPS}

    apps: List[Dict[str, Any]] = []
    covered = set()
    for pid in sorted(found, key=lambda i: found[i]["since"]):
        chain = [pid]  # the program and what started it: "npm start" and the server it runs are one application
        while found[chain[-1]]["parent"] in found and found[chain[-1]]["parent"] not in chain:
            chain.append(found[chain[-1]]["parent"])
        ours = next((a for a in reversed(chain) if a in started), None)
        top = ours or next((a for a in reversed(chain) if not found[a]["tool"]), None)
        if top is None:
            continue
        covered.add((pid, top))
    for top in dict.fromkeys(t for _, t in sorted(covered, key=lambda c: found[c[1]]["since"])):
        family = [found[p] for p, t in covered if t == top]
        ports = sorted({port for p in family for port in p["ports"]})
        if not ports and not any(p["own"] for p in family):
            continue
        head = found[top]
        shown = head
        if head["tool"]:  # a shell or the sandbox: name what runs in it
            family.sort(key=lambda p: (not p["own"], p["tool"], p["since"]))
            shown = family[0] if family[0]["own"] else head
        command = scrub_secrets(" ".join(shown["line"]))[:MAX_COMMAND]
        apps.append({"pid": top, "command": command, "ports": ports, "folder": head["folder"],
                     "uptime_seconds": max(0, round(time.time() - head["since"])), "fix_branch": head["fix_branch"],
                     "started_by_jarvis": top in started, "part": _part(head["folder"], command)})
    known = {a["pid"] for a in apps}
    rest = {t for _, t in covered} - known
    return {"success": True, "running": bool(apps), "apps": apps, "other_programs": len(rest)}
