"""A separate copy of a project to fix it in, so the owner's folder is never written to.

A workspace is a git worktree outside the project, on a new branch `jarvis/fix-...`. Tests and patches run there.

    keep      the tests passed after the last change: commit the changed files, leave the branch for the owner to
              review, remove the worktree. Nothing is merged and the owner's checked-out branch does not move.
              With `stay` the worktree remains until it is released, so that the fixed version can be run.
    discard   remove the worktree and the branch. The repository has the same branches as before.

Uncommitted work is only included when the owner approved that. It is then recorded as its own first commit on the fix
branch, without touching the owner's files, index or stash.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from agent.jarvis_agent.coding.process import child_env

GIT_SECONDS = 120
IDLE_SECONDS = 2 * 3600  # a workspace nobody used for this long was abandoned
# Programs a repository can configure must not run because JARVIS looks at it.
_SAFE = ["--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
         "-c", "commit.gpgSign=false", "-c", "user.name=JARVIS", "-c", "user.email=jarvis@localhost"]


class WorkspaceError(ValueError):
    """The workspace cannot be made or used. The message is for the owner."""


def git(folder: Path, *args: str, index: Optional[str] = None, check: bool = True) -> str:
    env = {k: v for k, v in child_env().items() if not k.startswith("GIT_")}
    env.update({"GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", **({"GIT_INDEX_FILE": index} if index else {})})
    try:
        done = subprocess.run(["git", *_SAFE, "-C", str(folder), *args], capture_output=True, env=env,
                              timeout=GIT_SECONDS, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkspaceError(f"git is not usable here: {exc}") from exc
    if check and done.returncode != 0:
        raise WorkspaceError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()[-400:]}")
    return done.stdout.decode(errors="surrogateescape") if done.returncode == 0 else ""


def uncommitted(project: Path) -> List[str]:
    """Changed, staged and new files of the repository the project is in (ignored files do not count)."""
    out = git(project, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--ignore-submodules=none")
    return sorted(entry[3:] for entry in out.split("\0") if entry)


def fingerprint(repo: Path) -> str:
    """Content, kind and permissions of every file git does not ignore."""
    digest = hashlib.sha256()
    for name in sorted(set(git(repo, "ls-files", "-z", "-c", "-o", "--exclude-standard").split("\0")) - {""}):
        path = repo / name
        digest.update(name.encode(errors="surrogateescape") + b"\0")
        if path.is_symlink():
            digest.update(b"link" + os.fsencode(os.readlink(path)))
        elif path.is_file():
            digest.update(oct(path.stat().st_mode).encode())
            with path.open("rb") as fh:
                digest.update(hashlib.file_digest(fh, "sha256").digest())
        else:
            digest.update(b"missing")
    return digest.hexdigest()


@dataclass
class Workspace:
    id: str
    project: str  # the owner's project folder
    repo: str  # the repository it is in
    tree: str  # the worktree
    path: str  # the project inside the worktree
    branch: str
    base: str  # commit the fix starts from
    before: str  # fingerprint of the owner's files
    included: List[str] = field(default_factory=list)  # uncommitted files the owner allowed us to include
    changed: List[str] = field(default_factory=list)  # files patched here, relative to the project
    verified: bool = False  # the tests passed after the last change
    kept: bool = False  # committed: from now on only the worktree may be removed, never the branch
    in_use: bool = False  # a program that was started here is still running
    used_at: float = field(default_factory=time.time)


class Workspaces:
    def __init__(self, base: Optional[Path] = None, gate=None):
        cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        self.base = Path(base) if base else cache / "jarvis" / "worktrees" / "local"
        self.gate = gate  # so tests of an allow-listed project are also allowed in its workspace
        self._open: Dict[str, Workspace] = {}
        self._lock = threading.RLock()

    # --- life cycle -------------------------------------------------------------------------------
    def check(self, project: Path) -> List[str]:
        """Raises WorkspaceError if the project cannot be fixed safely. Returns its uncommitted files."""
        try:
            top = git(project, "rev-parse", "--show-toplevel").strip()
        except WorkspaceError as exc:
            raise WorkspaceError(f"{project.name} is not a git repository, so a fix could not be kept apart from "
                                 "your files") from exc
        if not git(project, "rev-parse", "--verify", "-q", "HEAD", check=False).strip():
            raise WorkspaceError(f"{project.name} has no commit yet, so there is nothing to start a branch from")
        if (project / "node_modules").is_dir() and not git(project, "ls-files", "node_modules", check=False):
            raise WorkspaceError(f"{project.name} uses node_modules, which a separate branch folder does not contain. "
                                 "Fixing such projects is not supported yet")
        return uncommitted(Path(top))

    def create(self, project: Path, approved: Optional[List[str]] = None) -> Workspace:
        """`approved` are the uncommitted files the owner agreed to include. Anything else stops here."""
        project = project.resolve()
        with self._lock:
            self.expire()
            dirty = self.check(project)
            if dirty and dirty != sorted(approved or []):
                raise WorkspaceError(f"{project.name} has uncommitted changes ({', '.join(dirty[:5])}"
                                     f"{', ...' if len(dirty) > 5 else ''}). Commit them, or approve including them")
            repo = Path(git(project, "rev-parse", "--show-toplevel").strip()).resolve()
            before = fingerprint(repo)
            start = self._snapshot(repo) if dirty else git(repo, "rev-parse", "HEAD").strip()
            ident = secrets.token_hex(16)
            branch = f"jarvis/fix-{time.strftime('%Y%m%d-%H%M%S')}-{ident[:6]}"
            self.base.mkdir(parents=True, exist_ok=True, mode=0o700)
            tree = self.base / ident
            made = Workspace(ident, str(project), str(repo), str(tree), str(tree / project.relative_to(repo)), branch,
                             start, before, dirty)
            self._open[ident] = made
            self._note(made)  # first, so a crash in the next line can be cleaned up
            try:
                git(repo, "worktree", "add", "-q", "-b", branch, str(tree), start)
            except WorkspaceError:
                self.discard(ident)
                raise
            if self.gate is not None:
                self.gate.engine.workspaces[Path(made.path).resolve()] = project
            return made

    @staticmethod
    def _snapshot(repo: Path) -> str:
        """A commit of HEAD plus the uncommitted files, made with a temporary index."""
        with tempfile.TemporaryDirectory() as tmp:
            index = str(Path(tmp) / "index")
            git(repo, "read-tree", "HEAD", index=index)
            git(repo, "add", "-A", index=index)
            tree = git(repo, "write-tree", index=index).strip()
        return git(repo, "commit-tree", tree, "-p", "HEAD", "-m", "Uncommitted work at the start of a JARVIS fix").strip()

    def get(self, ident: Any, project: Optional[Path] = None) -> Workspace:
        with self._lock:
            found = self._open.get(ident) if isinstance(ident, str) else None
            if found is None or (project is not None and Path(found.project) != project.resolve()):
                raise WorkspaceError("there is no such fix in progress for this project")
            found.used_at = time.time()
            return found

    def at(self, path: Path) -> Optional[Workspace]:
        """The workspace a file or folder is in."""
        path = path.resolve()
        with self._lock:
            return next((w for w in self._open.values() if Path(w.tree).resolve() in (path, *path.parents)), None)

    def patched(self, path: Path) -> None:
        found = self.at(path)
        if found is not None:
            # Python trusts its cached bytecode when size and time (in seconds) match, so a quick patch could be missed.
            for cached in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
                cached.unlink(missing_ok=True)
            name = path.resolve().relative_to(Path(found.tree).resolve()).as_posix()
            found.verified = False
            if name not in found.changed:
                found.changed.append(name)
            self._note(found)

    def tested(self, path: Path, passed: bool) -> None:
        found = self.at(path)
        if found is not None:
            found.verified = passed
            self._note(found)

    def keep(self, ident: str, stay: bool = False) -> Dict[str, Any]:
        """Commit the patched files on the fix branch and remove the worktree, or with `stay` leave it for now."""
        with self._lock:
            found = self.get(ident)
            if found.kept:
                return self.release(ident)
            if not found.changed:
                raise WorkspaceError("nothing was changed, so there is no branch to keep")
            if not found.verified:
                raise WorkspaceError("the tests have not passed since the last change")
            tree = Path(found.tree)
            git(tree, "add", "-f", "--", *found.changed)  # only these: not caches or files the tests wrote
            git(tree, "commit", "-q", "-m", f"Fix by JARVIS: {', '.join(found.changed)}\n\nThe project's tests pass. "
                "Not reviewed yet.", "--", *found.changed)
            commit = git(tree, "rev-parse", "HEAD").strip()
            stat = git(tree, "diff", "--stat", found.base, commit).strip()
            found.kept = True
            if stay:
                self._note(found)
            else:
                self._remove_tree(found)
            return {"branch": found.branch, "commit": commit, "diff_stat": stat, "changed": found.changed,
                    "included": found.included, "unchanged": self._unchanged(found)}

    def release(self, ident: str) -> Dict[str, Any]:
        """Remove the worktree of a kept branch, unless a program still runs in it."""
        with self._lock:
            found = self.get(ident)
            if not found.in_use:
                self._remove_tree(found)
            return {"branch": found.branch, "unchanged": self._unchanged(found)}

    def started(self, path: Path) -> Optional[str]:
        """A program keeps running in this folder. Returns the workspace to give to `ended` afterwards."""
        found = self.at(path)
        if found is not None:
            found.in_use = True
        return found.id if found else None

    def ended(self, ident: str) -> None:
        with self._lock:
            found = self._open.get(ident)
            if found is not None:
                found.in_use = False
                if found.kept:
                    self._remove_tree(found)

    def discard(self, ident: str) -> Dict[str, Any]:
        with self._lock:
            found = self.get(ident)
            if found.kept:
                self._remove_tree(found)
                return {"branch_removed": False, "unchanged": self._unchanged(found)}
            self._remove_tree(found)
            git(Path(found.repo), "branch", "-D", "-q", found.branch, check=False)
            left = git(Path(found.repo), "for-each-ref", f"refs/heads/{found.branch}", check=False).strip()
            return {"branch_removed": not left, "unchanged": self._unchanged(found)}

    @staticmethod
    def _unchanged(found: Workspace) -> bool:
        """Whether the owner's files are exactly as they were (the owner may have edited them meanwhile)."""
        return fingerprint(Path(found.repo)) == found.before

    def _remove_tree(self, found: Workspace) -> None:
        git(Path(found.repo), "worktree", "remove", "--force", "--force", found.tree, check=False)
        if Path(found.tree).is_dir() and Path(found.tree).parent == self.base:  # only ever our own folder
            shutil.rmtree(found.tree, ignore_errors=True)
        self._open.pop(found.id, None)
        (self.base / f"{found.id}.json").unlink(missing_ok=True)
        if self.gate is not None:
            self.gate.engine.workspaces.pop(Path(found.path).resolve(), None)

    # --- after a crash or a lost connection ---------------------------------------------------------
    def _note(self, found: Workspace) -> None:
        (self.base / f"{found.id}.json").write_text(json.dumps(asdict(found)))

    def expire(self) -> None:
        for found in list(self._open.values()):
            if not found.in_use and time.time() - found.used_at > IDLE_SECONDS:
                self.discard(found.id)

    def recover(self, still_used: Iterable[str] = ()) -> int:
        """Remove what an earlier run of this node left behind, except the copies an interrupted plan will continue
        in. Branches that were kept are not touched."""
        count = 0
        for note in self.base.glob("*.json") if self.base.is_dir() else []:
            try:
                found = Workspace(**json.loads(note.read_text()))
            except (OSError, ValueError, TypeError):
                continue
            if found.id in self._open or found.id != note.stem or Path(found.tree) != self.base / found.id:
                continue
            self._open[found.id] = found
            if found.id in still_used and Path(found.path).is_dir():
                found.in_use, found.used_at = False, time.time()
                if self.gate is not None:
                    self.gate.engine.workspaces[Path(found.path).resolve()] = Path(found.project)
                continue
            try:
                self.discard(found.id)
                count += 1
            except WorkspaceError:  # the project is gone
                self._open.pop(found.id, None)
        return count
