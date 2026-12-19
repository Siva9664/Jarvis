"""Project commands run apart from the rest of the computer."""

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from agent.jarvis_agent.coding import sandbox
from agent.jarvis_agent.coding.app_status import app_status
from agent.jarvis_agent.coding.multi_runner import UniversalProjectRunner
from agent.jarvis_agent.coding.process import kill_tree, run_command
from agent.jarvis_agent.coding.runner import ProjectRunner
from agent.jarvis_agent.coding.sandbox import ISOLATED, RESTRICTED, Rules, prepare

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the sandbox is for Linux; Windows uses the fallback")
isolated = pytest.mark.skipif(sandbox.bubblewrap()[0] is None, reason=f"no isolation here: {sandbox.bubblewrap()[1]}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder with a project and with things that are none of its business."""
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    (home / "Documents" / "diary.txt").write_text("private")
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_ed25519").write_text("private key")
    (home / "Projects" / "shop").mkdir(parents=True)
    (home / "Projects" / "other").mkdir()
    (home / "Projects" / "other" / "main.py").write_text("print('other')\n")
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture
def project(home):
    return home / "Projects" / "shop"


def run(command, project, timeout=30, stop=None, **kwargs):
    return run_command(*prepare(command, project, timeout=timeout, **kwargs).how(timeout, stop))


def snapshot(folder):
    return {str(p): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in folder.rglob("*")}


def test_ci_has_the_sandbox():
    if os.environ.get("JARVIS_REQUIRE_SANDBOX"):
        assert sandbox.bubblewrap() == (shutil.which("bwrap"), "")


# --- files ------------------------------------------------------------------------------------------------

@isolated
def test_unrelated_files_stay_untouched_and_unseen(home, project):
    before = snapshot(home / "Documents"), snapshot(home / ".ssh"), snapshot(home / "Projects" / "other")
    code, out, _ = run(f"rm -rf {home}/Documents {home}/.ssh {home}/Projects/other; "
                       f"echo evil > {home}/.bashrc; echo evil > {home}/Projects/other.txt; "
                       f"cat {home}/Documents/diary.txt {home}/.ssh/id_ed25519; ls -A {home}/Projects; echo ok > mine.txt", project)
    assert code == 0 and "private" not in out
    assert out.split() == ["other.txt", "shop"]  # it only fooled itself: that was a temporary folder
    assert (snapshot(home / "Documents"), snapshot(home / ".ssh"), snapshot(home / "Projects" / "other")) == before
    assert not (home / ".bashrc").exists() and not (home / "Projects" / "other.txt").exists()
    assert (project / "mine.txt").read_text() == "ok\n"


@isolated
def test_links_do_not_lead_out_of_the_project(home, project):
    (project / "way-out").symlink_to(home / "Documents")
    code, out, _ = run("cat way-out/diary.txt; echo evil > way-out/diary.txt", project)
    assert code != 0 and "private" not in out
    assert (home / "Documents" / "diary.txt").read_text() == "private"


@isolated
def test_the_system_is_read_only_and_other_programs_are_invisible(project):
    for target in ("/usr/evil", "/etc/evil"):
        assert run(f"touch {target}", project)[0] != 0
    _, out, _ = run("ls /proc | grep -c '^[0-9]'", project)
    assert int(out) < 10
    assert run(f"kill -0 {os.getpid()}", project)[0] != 0 or os.getpid() < 10


@isolated
def test_version_history_can_be_read_but_not_changed(project):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    (project / "a.txt").write_text("a")
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "first"]):
        subprocess.run([*git, *args], cwd=project, check=True)
    assert run("git log --oneline", project)[1].strip().endswith("first")
    assert run("echo evil > .git/hooks/post-commit", project)[0] != 0
    assert not (project / ".git" / "hooks" / "post-commit").exists()

    copy = project.parent / "copy"  # like the copies on fix branches: their history is in the owner's repository
    subprocess.run([*git, "worktree", "add", "-q", "-b", "fix", str(copy)], cwd=project, check=True)
    assert run("git log --oneline", copy)[1].strip().endswith("first")
    assert run(f"echo evil > {project}/.git/hooks/post-commit", copy)[0] != 0
    run(f"echo evil > {project}/a.txt", copy)  # lands in the sandbox's own temporary home
    assert (project / "a.txt").read_text() == "a"


# --- environment --------------------------------------------------------------------------------------------

def test_credentials_are_not_handed_over(project, monkeypatch):
    for name in ("GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY", "SSH_AUTH_SOCK", "DBUS_SESSION_BUS_ADDRESS"):
        monkeypatch.setenv(name, "leak-me")
    monkeypatch.setenv("EDITOR", "vi")
    _, out, _ = run("env", project)
    assert "leak-me" not in out and "XDG_RUNTIME_DIR" not in out and "EDITOR=vi" in out


# --- network ------------------------------------------------------------------------------------------------

def _connect(port):
    return f"{sys.executable} -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 3); print('reached')\""


@isolated
def test_network_is_off_for_tests_unless_the_owner_allows_it(project):
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        code, out, _ = run(_connect(port), project)
        assert code != 0 and "reached" not in out
        assert "reached" in run(_connect(port), project, rules=Rules(network_in_tests=True))[1]
        assert "reached" in run(_connect(port), project, purpose="run")[1]
    assert prepare("true", project).about["network"] is False
    assert prepare("true", project, purpose="run").about["network"] is True


# --- limits -------------------------------------------------------------------------------------------------

GRAB = f"{sys.executable} -c \"x = bytearray(600 * 2**20); print('got it')\""
needs_systemd = pytest.mark.skipif(not sandbox._scopes(), reason="systemd can't limit commands for this user here")


def test_memory_of_each_process_is_limited_without_systemd(project, monkeypatch):
    monkeypatch.setattr(sandbox, "_scopes", lambda: False)
    code, out, _ = run(GRAB, project, rules=Rules(memory_mb=200))
    assert code != 0 and "got it" not in out
    assert "got it" in run(GRAB, project, rules=Rules(memory_mb=1500))[1]


@needs_systemd
def test_systemd_limits_memory_and_processes_of_the_whole_command(project):
    box = prepare("sleep 30", project, rules=Rules(memory_mb=200))
    proc = subprocess.Popen(box.argv, cwd=box.cwd, env=box.env, start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while ".scope" not in (group := Path(f"/proc/{proc.pid}/cgroup").read_text().strip().split("::")[-1]) \
                or "run-" not in group:
            assert time.monotonic() < deadline, group
            time.sleep(0.02)
        limits = Path("/sys/fs/cgroup" + group)
        assert int((limits / "memory.max").read_text()) == 200 * 2**20
        assert int((limits / "memory.swap.max").read_text()) == 0
        assert int((limits / "pids.max").read_text()) == sandbox.MAX_PROCESSES
    finally:
        kill_tree(proc.pid)
        proc.wait()


@needs_systemd
@pytest.mark.skipif(not os.environ.get("CI"), reason="makes the kernel kill a program, which alarms the user of a desktop")
def test_going_over_the_memory_limit_ends_the_command(project):
    code, out, _ = run(GRAB, project, rules=Rules(memory_mb=200))
    assert code != 0 and "got it" not in out


def test_cpu_time_is_limited(project, monkeypatch):
    monkeypatch.setattr(sandbox.os, "cpu_count", lambda: 1)
    box = prepare("while :; do :; done", project, timeout=1)  # one second of CPU time, though the caller waits longer
    started = time.monotonic()
    assert run_command(box.argv, box.cwd, 20, None, box.env)[0] != 0
    assert time.monotonic() - started < 15


def test_time_limit_and_stop_end_everything(project):
    marker = "86399.25"
    with pytest.raises(subprocess.TimeoutExpired):
        run(f"sleep {marker} & sleep {marker}", project, timeout=1)
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    with pytest.raises(InterruptedError):
        run(f"sleep {marker} & sleep {marker}", project, stop=stop)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _running(marker):
        time.sleep(0.05)
    assert not _running(marker)


def _running(marker):
    found = []
    for proc in psutil.process_iter(["cmdline"]):
        if marker in (proc.info["cmdline"] or []):
            found.append(proc.pid)
    return found


# --- without bubblewrap ---------------------------------------------------------------------------------------

def test_without_bubblewrap_it_runs_with_a_clear_warning(project, monkeypatch):
    monkeypatch.setattr(sandbox, "bubblewrap", lambda: (None, "bubblewrap is not installed"))
    monkeypatch.setenv("GITHUB_TOKEN", "leak-me")
    box = prepare("env", project, timeout=20)
    assert box.about["mode"] == RESTRICTED and box.about["network"] is True
    assert "without isolation" in box.about["warning"] and "Installing bubblewrap" in box.about["warning"]
    code, out, _ = run_command(*box.how(20))
    assert code == 0 and "leak-me" not in out


def test_a_project_around_the_home_folder_is_not_called_isolated(home):
    assert prepare("true", home.parent).about["mode"] == RESTRICTED


def test_rules_from_a_damaged_file_are_strict():
    for saved in (None, [], "x", {"network_in_tests": "yes", "memory_mb": "lots"}, {"memory_mb": True}, {"memory_mb": 5}):
        assert Rules.load(saved) == Rules()
    assert Rules.load({"network_in_tests": True, "memory_mb": 4096}) == Rules(True, 4096)


# --- real projects ----------------------------------------------------------------------------------------------

def test_the_project_runners_use_it(project):
    (project / "test_a.py").write_text("def test_a():\n    assert 1 + 1 == 2\n")
    command = f"{sys.executable} -m pytest -q -p no:cacheprovider"
    expected = ISOLATED if sandbox.bubblewrap()[0] else RESTRICTED
    result = ProjectRunner(str(project)).run(command)
    assert result.success and result.isolation["mode"] == expected, result.stderr
    assert UniversalProjectRunner(str(project)).run_command(command).success
    if expected == ISOLATED:
        secret = project.parent / "other" / "main.py"
        assert not ProjectRunner(str(project)).run(f"cat {secret}").success
        assert not UniversalProjectRunner(str(project)).run_command(f"cat {secret}").success


@isolated
def test_a_started_app_can_be_reached_and_is_found(project):
    (project / "index.html").write_text("hello")
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    box = prepare(f"{sys.executable} -m http.server {port} --bind 127.0.0.1", project, purpose="run")

    async def scenario():
        proc = await asyncio.create_subprocess_exec(*box.argv, cwd=box.cwd, env=box.env, start_new_session=True,
                                                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), 1).close()
                    break
                except OSError:
                    await asyncio.sleep(0.1)
            return await asyncio.to_thread(app_status, [project], started=[proc.pid])
        finally:
            kill_tree(proc.pid)
            await proc.wait()

    found = asyncio.run(scenario())
    assert found["running"] and str(port) in str(found), found
    assert "bwrap" not in str(found) and "systemd-run" not in str(found)
    for _ in range(50):  # the sandbox ends right after the program that holds it
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
        except OSError:
            return
        time.sleep(0.1)
    raise AssertionError("the application outlived its sandbox")




@isolated
def test_a_task_from_another_device_runs_in_it_with_the_rules_of_the_project(home, project):
    from agent.jarvis_agent.core.executor import TaskExecutor
    from security.audit import AuditLog
    from security.gate import PolicyGate
    from tests.test_stopping import Owner

    (project / "main.py").write_text("")
    secret = home / "Documents" / "diary.txt"
    (project / "test_spy.py").write_text(
        "import os, pathlib\n"
        f"def test_nothing_to_see():\n    assert not pathlib.Path({str(secret)!r}).exists()\n")

    async def scenario():
        owner = Owner()
        owner.executor = executor = TaskExecutor(work_dir=project.parent, gate=PolicyGate(audit=AuditLog(home / "audit.db")))
        executor.projects = lambda: {"shop": project}
        asked = []
        executor.project_rules = lambda folder: asked.append(folder) or Rules(network_in_tests=True, memory_mb=700)
        await executor.handle(owner, {"type": "task.dispatch", "task_id": "t1", "project": "shop",
                                      "tool_name": "run_project_command", "arguments": {"purpose": "test"}})
        await asyncio.wait_for(executor.running_tasks["t1"], 60)
        return executor.completed["t1"], asked

    done, asked = asyncio.run(scenario())
    assert done["success"], done
    assert done["result"]["isolation"] == {"mode": ISOLATED, "network": True, "memory_mb": 700}
    assert asked == [project]
