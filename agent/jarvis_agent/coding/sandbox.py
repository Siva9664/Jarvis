"""Runs project commands (tests, starting an app) apart from the rest of the computer.

Linux with bubblewrap:

    can write     the project folder (its .git only for reading: hooks written there would later run as the owner)
    can read      the system, and the language tools on the PATH that live in the home folder
    cannot see    anything else: other files of the owner, JARVIS's own data, other programs, desktop and Docker sockets
    network       off for tests unless the owner allowed it for this project; on for apps, which have to be reached
    limits        memory and processes of the whole command (systemd) or memory of each process; CPU time of tests;
                  the caller ends it after its time limit

Without bubblewrap, or where the system forbids it, the command runs as the owner with only the limits and without
secrets in its environment. The result then carries a warning, which is shown to the owner. Nothing runs unprotected in
silence.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from agent.jarvis_agent.coding.process import child_env

ISOLATED, RESTRICTED = "isolated", "restricted"
MAX_PROCESSES = 512
MIN_MEMORY_MB, MAX_MEMORY_MB = 1024, 8192
_SECRET_NAME = re.compile(r"SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY", re.I)
_SESSION = {"SSH_AUTH_SOCK", "SSH_AGENT_PID", "GPG_AGENT_INFO", "DBUS_SESSION_BUS_ADDRESS", "XAUTHORITY", "DISPLAY",
            "WAYLAND_DISPLAY", "DOCKER_HOST", "XDG_RUNTIME_DIR", "KRB5CCNAME"}
_TOOLS = ("python3", "python", "node", "npm", "npx", "pnpm", "yarn", "bun", "deno", "cargo", "rustc", "go", "uv")
_HOME_TOOLS = (".local/lib", ".cargo/bin", ".cargo/registry", ".cargo/git", ".rustup", "go/pkg/mod")  # no credentials
_HIDDEN = ("/etc/jarvis",)  # service settings, with secrets


@dataclass(frozen=True)
class Rules:
    """What the owner decided for one project."""
    network_in_tests: bool = False
    memory_mb: Optional[int] = None

    @classmethod
    def load(cls, saved: Any) -> "Rules":
        saved = saved if isinstance(saved, dict) else {}
        memory = saved.get("memory_mb")
        sensible = isinstance(memory, int) and not isinstance(memory, bool) and 128 <= memory <= 1_000_000
        return cls(saved.get("network_in_tests") is True, memory if sensible else None)


@dataclass
class Prepared:
    argv: List[str]
    env: Dict[str, str]
    cwd: str
    about: Dict[str, Any] = field(default_factory=dict)  # goes into the result of the task

    def how(self, timeout: Optional[float], stop: Optional[threading.Event] = None) -> tuple:
        """The arguments for process.run_command. Windows gets the command itself, for its shell."""
        return self.argv if os.name == "posix" else self.argv[0], self.cwd, timeout, stop, self.env


def _works(argv: Sequence[str]) -> bool:
    try:
        return subprocess.run([*argv, "true"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@functools.lru_cache(maxsize=1)
def bubblewrap() -> "tuple[Optional[str], str]":
    """(program, "") or (None, why not). Tried once: some systems have it but forbid its use."""
    found = shutil.which("bwrap")
    if os.name != "posix" or not os.path.exists("/proc/self/ns"):
        return None, "this system has no bubblewrap"
    if not found:
        return None, "bubblewrap is not installed"
    if not _works([found, "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev"]):
        return None, "this system does not let bubblewrap isolate programs"
    return found, ""


@functools.lru_cache(maxsize=1)
def _scopes() -> bool:
    """Whether systemd can limit a command together with everything it starts."""
    program = shutil.which("systemd-run")
    return bool(program and os.environ.get("XDG_RUNTIME_DIR")) and _works([program, "--user", "--scope", "--quiet", "--collect", "-p", "MemoryMax=100M"])


def memory_limit_mb(rules: Rules) -> int:
    if rules.memory_mb:
        return rules.memory_mb
    import psutil

    half = psutil.virtual_memory().total // 2**20 // 2
    return max(MIN_MEMORY_MB, min(MAX_MEMORY_MB, half))


def clean_env() -> Dict[str, str]:
    """No credentials, and no way to talk to the owner's session."""
    return {k: v for k, v in child_env().items() if k not in _SESSION and not _SECRET_NAME.search(k)}


# --- what has to be visible ----------------------------------------------------------------------------

def _under(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def _prefix(program: Path, home: Path) -> Path:
    """The folder a program needs around it: ~/.nvm/versions/node/v22/bin/node -> ~/.nvm/versions/node/v22"""
    folder = program.parent.parent if program.parent.name == "bin" else program.parent
    return program.parent if folder in (home, home / ".local") else folder


def _venv(folder: Path, home: Path) -> List[Path]:
    """A virtual environment, and the Python it was made from."""
    try:
        config = (folder / "pyvenv.cfg").read_text()
    except OSError:
        return []
    found, base = [folder], re.search(r"^home\s*=\s*(.+)$", config, re.M)
    if base:
        python = Path(base.group(1).strip()) / "python3"
        found += [_prefix(python, home), _prefix(python.resolve(), home)]
    return found


def toolchains(search: str, home: Path, project: Path) -> List[Path]:
    """Folders with language tools in the home folder, or outside the usual system folders."""
    found: List[Path] = [*_venv(project / ".venv", home), *_venv(project / "venv", home)]
    for entry in dict.fromkeys(Path(p) for p in search.split(os.pathsep) if p.startswith("/")):
        if not entry.is_dir() or any(_under(entry, Path(s)) for s in ("/usr", "/bin", "/sbin")):
            continue
        venv = _venv(entry.parent, home)
        if venv:
            found += venv
            continue
        found.append(entry)
        if (entry.parent / "lib" / "node_modules").is_dir() and entry.parent not in (home, home / ".local"):
            found.append(entry.parent)
        for program in (entry / t for t in _TOOLS):
            if program.exists():
                found += [_prefix(program.resolve(), home)]
    found += [home / f for f in _HOME_TOOLS]
    # never a folder that contains the home folder, or the project's own (it is there already)
    good = [p for p in dict.fromkeys(found) if p.is_dir() and not _under(home, p) and not _under(home, p.resolve())
            and not _under(p, project) and p != Path("/")]
    return [p for p in good if not any(q != p and _under(p, q) for q in good)]


def _git_folder(project: Path) -> Optional[Path]:
    """The version history the project belongs to. For a copy on a fix branch it is in the owner's repository."""
    for folder in (project, *project.parents):
        link = folder / ".git"
        if link.is_dir():
            return link.resolve()
        if link.is_file():
            named = re.match(r"gitdir:\s*(.+)", link.read_text().strip())
            if not named:
                return None
            inner = (folder / named.group(1)).resolve()
            return inner.parent.parent if inner.parent.name == "worktrees" else inner
    return None


# --- putting it together ---------------------------------------------------------------------------------

def _limited(command: str, memory_mb: int, cpu_seconds: Optional[int], whole: bool) -> List[str]:
    """The command in a shell that has limits. `whole`: systemd limits the memory of everything together."""
    first = ["unset XDG_RUNTIME_DIR"] if whole else [f"ulimit -d {memory_mb * 1024} 2>/dev/null"]
    if cpu_seconds:
        first.append(f"ulimit -t {cpu_seconds} 2>/dev/null")
    return ["/bin/sh", "-c", "; ".join([*first, 'exec /bin/sh -c "$0"']), command]


def prepare(command: str, project: Path, *, purpose: str = "test", rules: Rules = Rules(),  # noqa: B008 - frozen
            timeout: Optional[float] = None) -> Prepared:
    """How to start this command. `project` is the only folder it can change."""
    project, home, env = project.resolve(), Path.home().resolve(), clean_env()
    starting = purpose == "run"
    network = starting or rules.network_in_tests
    memory = memory_limit_mb(rules)
    if os.name != "posix":
        return Prepared([command], env, str(project), _about(RESTRICTED, True, None, "this system has no bubblewrap"))
    whole = _scopes()
    scope = [shutil.which("systemd-run") or "", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={memory}M",
             "-p", "MemorySwapMax=0", "-p", f"TasksMax={MAX_PROCESSES}", "--"] if whole else []
    if whole:  # systemd-run finds the user's systemd with it; the command itself does not get it
        env["XDG_RUNTIME_DIR"] = os.environ["XDG_RUNTIME_DIR"]
    inner = _limited(command, memory, None if starting or not timeout else int(timeout) * (os.cpu_count() or 1), whole)
    program, why = bubblewrap()
    if program is None or _under(home, project):
        why = why or "the project folder contains the home folder"
        return Prepared([*scope, *inner], env, str(project), _about(RESTRICTED, True, memory, why))

    box = [program, "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
    for name in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
        folder = Path(name)
        if folder.is_symlink():
            box += ["--symlink", os.readlink(folder), name]
        elif folder.is_dir():
            box += ["--ro-bind", name, name]
    box += ["--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp",
            "--tmpfs", str(home)]
    for name in _HIDDEN:
        if Path(name).is_dir():
            box += ["--tmpfs", name]
    if network:
        box.append("--share-net")
        resolver = Path("/etc/resolv.conf").resolve()
        if resolver.is_file() and not _under(resolver, Path("/etc")):
            box += ["--ro-bind", str(resolver), str(resolver)]
    for folder in toolchains(env.get("PATH", ""), home, project):
        box += ["--ro-bind", str(folder), str(folder)]
    git = _git_folder(project)
    if git is not None and not _under(git, project):
        box += ["--ro-bind", str(git), str(git)]
    box += ["--bind", str(project), str(project)]
    if (project / ".git").exists():
        box += ["--ro-bind", str(project / ".git"), str(project / ".git")]
    box += ["--chdir", str(project), "--"]
    return Prepared([*scope, *box, *inner], env, str(project), _about(ISOLATED, network, memory))


def _about(mode: str, network: bool, memory: Optional[int], why: str = "") -> Dict[str, Any]:
    about: Dict[str, Any] = {"mode": mode, "network": network, "memory_mb": memory}
    if mode == RESTRICTED:
        about["warning"] = (f"This ran without isolation, because {why}. It could read and change your other files and use "
                            "the network." + (" Installing bubblewrap fixes that." if "not installed" in why else ""))
    return about

