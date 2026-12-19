"""Fixes happen on a separate branch in a separate folder; the owner's folder stays byte-identical."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.coding.workspace import WorkspaceError, Workspaces, uncommitted
from security.policy import Origin, PolicyEngine
from shared.constants import RiskLevel

BROKEN, FIXED = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"


def git(folder, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgSign=false", "-C",
                           str(folder), *args], check=True, capture_output=True, text=True, env=env).stdout


def make_repo(folder: Path) -> Path:
    """Commit everything in `folder` as a new repository."""
    git(folder, "init", "-q", "-b", "main")
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "start")
    return folder


def snapshot(folder: Path) -> dict:
    """Every file, link and folder outside .git: content, mode and modification time. Plus the state git shows."""
    found = {}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if relative.parts[0] == ".git":
            continue
        info = path.lstat()
        content = os.readlink(path) if path.is_symlink() else \
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
        found[str(relative)] = (content, info.st_mode, info.st_mtime_ns)
    found["git"] = (git(folder, "for-each-ref"), git(folder, "symbolic-ref", "HEAD"), git(folder, "stash", "list"),
                    git(folder, "worktree", "list"), git(folder, "diff", "--cached"),
                    git(folder, "status", "--porcelain", "--ignored"))
    return found


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "app"
    (folder / "data").mkdir(parents=True)
    (folder / "calc.py").write_text(BROKEN)
    (folder / "check.py").write_text("from calc import add\nopen('written-by-test', 'w').close()\nassert add(2, 3) == 5\n")
    (folder / "run.sh").write_text("#!/bin/sh\n")
    (folder / "run.sh").chmod(0o755)
    (folder / "link").symlink_to("calc.py")
    (folder / ".gitignore").write_text("*.log\n__pycache__/\n")
    make_repo(folder)
    (folder / "debug.log").write_text("ignored, and still mine")
    return folder


@pytest.fixture
def spaces(tmp_path):
    return Workspaces(tmp_path / "trees")


def fixer(project, spaces, *answers):
    class Model:
        def __init__(self):
            self.answers = list(answers)

        def chat(self, **kw):
            answer = self.answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return {"message": {"content": f"```python\n{answer}```"}}
    return AutonomousFixer(str(project), client=Model(), perform=lambda tool, args, run, untrusted=False: run(),
                           workspaces=spaces)


def fix(project, spaces, *answers, **kw):
    return fixer(project, spaces, *answers).fix_and_verify("python3 check.py", max_iterations=3, verbose=False, **kw)


def test_successful_fix_is_left_on_a_branch_and_not_merged(project, spaces):
    before = snapshot(project)
    result = fix(project, spaces, FIXED)
    after = snapshot(project)
    assert result["success"] and result["unchanged"] and result["changed"] == ["calc.py"]
    assert {k: v for k, v in before.items() if k != "git"} == {k: v for k, v in after.items() if k != "git"}
    assert before["git"][1:] == after["git"][1:]  # same branch, index, stash and worktrees; only one new branch
    branch = result["branch"]
    assert git(project, "branch", "--format=%(refname:short)").split() == [branch, "main"]
    assert git(project, "show", f"{branch}:calc.py") == FIXED
    assert git(project, "diff", "--name-only", "main", branch).split() == ["calc.py"]  # not the file the test wrote
    assert git(project, "log", "--format=%an", f"main..{branch}").split() == ["JARVIS"]
    assert list(spaces.base.iterdir()) == []


@pytest.mark.parametrize("answers, why", [
    (["def add(a, b):\n    return 0\n", "def add(a, b):\n    return 1\n", "def add(a, b):\n    return 2\n"], "max attempts"),
    (["def (", "def (", "def ("], "invalid output"),
    ([RuntimeError("model crashed")], "crash"),
    ([KeyboardInterrupt()], "interrupted"),
])
def test_failed_fix_leaves_everything_byte_identical(project, spaces, answers, why):
    before = snapshot(project)
    try:
        assert not fix(project, spaces, *answers)["success"]
    except (RuntimeError, KeyboardInterrupt):
        assert why in ("crash", "interrupted")
    assert snapshot(project) == before
    assert list(spaces.base.iterdir()) == []


def test_refused_patch_leaves_everything_byte_identical(project, spaces):
    from security.gate import PolicyDenied

    def perform(tool, args, run, untrusted=False):
        if tool == "write_file":
            raise PolicyDenied("refused by the owner")
        return run()

    before = snapshot(project)
    work = fixer(project, spaces, FIXED)
    work.perform = perform
    assert "refused" in work.fix_and_verify("python3 check.py", verbose=False)["error"]
    assert snapshot(project) == before


@pytest.mark.parametrize("change", ["edited", "staged", "new", "deleted"])
def test_uncommitted_work_stops_the_fix_unless_approved(project, spaces, change):
    if change == "deleted":
        (project / "run.sh").unlink()
    elif change == "new":
        (project / "notes.txt").write_text("mine\n")
    else:
        (project / "calc.py").write_text(BROKEN + "# my unfinished work\n")
        if change == "staged":
            git(project, "add", "calc.py")
    before, dirty = snapshot(project), uncommitted(project)
    assert len(dirty) == 1
    refused = fix(project, spaces, FIXED)
    assert not refused["success"] and "uncommitted changes" in refused["error"] and dirty[0] in refused["error"]
    assert snapshot(project) == before
    assert not fix(project, spaces, FIXED, uncommitted=["something-else.py"])["success"]  # approval was for other files

    done = fix(project, spaces, FIXED, uncommitted=dirty)
    assert done["success"] and done["included"] == dirty
    after = snapshot(project)
    assert {k: v for k, v in before.items() if k != "git"} == {k: v for k, v in after.items() if k != "git"}
    assert before["git"][1:] == after["git"][1:]
    assert git(project, "rev-list", "--count", f"main..{done['branch']}").strip() == "2"  # own work, then the fix


def test_failed_fix_with_approved_uncommitted_work_is_restored_too(project, spaces):
    (project / "calc.py").write_text(BROKEN + "# mine\n")
    git(project, "add", "calc.py")
    (project / "calc.py").write_text(BROKEN + "# mine, newer\n")
    before = snapshot(project)
    assert not fix(project, spaces, "def (", "def (", "def (", uncommitted=uncommitted(project))["success"]
    assert snapshot(project) == before


def test_projects_that_cannot_be_kept_apart_are_refused(tmp_path, spaces):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.py").write_text("1/0\n")
    with pytest.raises(WorkspaceError, match="not a git repository"):
        spaces.create(plain)
    git(plain, "init", "-q")
    with pytest.raises(WorkspaceError, match="no commit"):
        spaces.create(plain)
    (plain / "node_modules").mkdir()
    (plain / "node_modules" / "x.js").write_text("")
    (plain / ".gitignore").write_text("node_modules\n")
    make_repo(plain)
    with pytest.raises(WorkspaceError, match="node_modules"):
        spaces.create(plain)


def test_only_verified_changes_can_be_kept(project, spaces):
    space = spaces.create(project)
    with pytest.raises(WorkspaceError, match="nothing was changed"):
        spaces.keep(space.id)
    target = Path(space.path) / "calc.py"
    spaces.tested(Path(space.path), True)
    target.write_text(FIXED)
    spaces.patched(target)  # a change after the last test
    with pytest.raises(WorkspaceError, match="not passed since"):
        spaces.keep(space.id)
    with pytest.raises(WorkspaceError, match="no such fix"):
        spaces.get(space.id, project.parent)
    (project / "owner.txt").write_text("edited meanwhile")
    assert spaces.discard(space.id) == {"branch_removed": True, "unchanged": False}  # said, not hidden


def test_repository_hooks_do_not_run(project, spaces):
    for hook in ("post-checkout", "pre-commit", "post-commit"):
        path = project / ".git" / "hooks" / hook
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!/bin/sh\ntouch {project.parent}/hook-ran\n")
        path.chmod(0o755)
    assert fix(project, spaces, FIXED)["success"]
    assert not (project.parent / "hook-ran").exists()


def test_project_in_a_subfolder_of_the_repository(tmp_path, spaces):
    part = tmp_path / "mono" / "services" / "api"
    part.mkdir(parents=True)
    (part / "calc.py").write_text(BROKEN)
    (part / "check.py").write_text("from calc import add\nassert add(2, 3) == 5\n")
    make_repo(tmp_path / "mono")
    result = fix(part, spaces, FIXED)
    assert git(tmp_path / "mono", "show", f"{result['branch']}:services/api/calc.py") == FIXED


def test_leftovers_of_a_crash_are_removed_and_kept_branches_stay(project, spaces):
    kept = fix(project, spaces, FIXED)["branch"]
    before = snapshot(project)
    left = spaces.create(project)
    (spaces.base / "other.json").write_text(json.dumps({"id": "x", "tree": "/"}))
    after_crash = Workspaces(spaces.base)  # a new process knows nothing
    assert after_crash.recover() == 1 and not Path(left.tree).exists()
    assert snapshot(project) == before and kept in git(project, "branch")


def test_policy_for_fix_branches(project, tmp_path):
    engine = PolicyEngine(local_file=tmp_path / "policy.local.json")
    clean = {"project_path": str(project), "uncommitted": []}
    assert engine.evaluate("start_fix", clean).risk == RiskLevel.SAFE
    assert engine.evaluate("start_fix", clean, Origin.UNTRUSTED).risk == RiskLevel.CONFIRM
    dirty = engine.evaluate("start_fix", dict(clean, uncommitted=["a.py"]))
    assert dirty.risk == RiskLevel.CONFIRM and "uncommitted" in dirty.reason

    class Gate:
        pass
    gate = Gate()
    gate.engine = engine
    engine.allow_project(str(project))
    spaces = Workspaces(tmp_path / "trees", gate)
    space = spaces.create(project)
    tests = {"command": "python3 -m pytest", "cwd": space.path}
    assert engine.evaluate("run_project_command", tests).risk == RiskLevel.SAFE  # like the project itself
    spaces.discard(space.id)
    assert engine.evaluate("run_project_command", tests).risk == RiskLevel.CONFIRM
