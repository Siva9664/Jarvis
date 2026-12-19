"""A stop must end the program itself, at whatever moment it arrives."""

import asyncio
import json
import os
import sys
from pathlib import Path

import psutil
import pytest

from agent.jarvis_agent.core.executor import TaskExecutor
from security.audit import AuditLog
from security.gate import PolicyGate
from shared.constants import RiskLevel

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process groups")


class Owner:
    """Approves everything at once."""

    def __init__(self):
        self.executor, self.messages = None, []

    async def send(self, raw):
        message = json.loads(raw)
        self.messages.append(message)
        if message["type"] == "approval.challenge":
            assert message["risk_level"] != RiskLevel.CONFIRM_PIN.value
            request = self.executor.open_request(message["approval_id"])
            self.executor.gate._answer(request.approval_id, request.task_id, request.action_hash, True, "owner",
                                       lambda: False)
            self.executor._settle(request.approval_id, True)


def make(tmp_path):
    owner = Owner()
    owner.executor = TaskExecutor(work_dir=tmp_path, gate=PolicyGate(audit=AuditLog(tmp_path / "audit.db")))
    return owner, owner.executor


def alive(marker):
    found = []
    for proc in psutil.process_iter():
        try:
            if proc.pid != os.getpid() and marker in " ".join(proc.cmdline()):
                found.append(proc)
        except psutil.Error:
            pass
    return found


@pytest.mark.parametrize("stop", ["cancel", "emergency_stop"])
def test_a_stop_while_the_program_is_being_started_leaves_nothing_running(tmp_path, monkeypatch, stop):
    launch = asyncio.create_subprocess_shell
    seconds = 4000 + os.getpid() % 1000  # `sleep <this>.<n>` is only ours

    async def slow_launch(*args, **kwargs):  # the program runs already, its launcher has not returned yet
        proc = await launch(*args, **kwargs)
        launched.set()
        await asyncio.sleep(0.2)
        return proc

    async def scenario():
        owner, executor = make(tmp_path)
        await executor.handle(owner, {"type": "task.dispatch", "task_id": "t1", "tool_name": "run_shell_command",
                                      "arguments": {"command": f"sleep {seconds}.1; true"}})
        await asyncio.wait_for(launched.wait(), 10)
        work = executor.running_tasks["t1"]
        executor.cancel("t1") if stop == "cancel" else executor.emergency_stop()
        await asyncio.wait_for(work, 5)
        assert executor.completed["t1"]["error"] == "cancelled"

    launched = asyncio.Event()
    monkeypatch.setattr(asyncio, "create_subprocess_shell", slow_launch)
    try:
        asyncio.run(scenario())
        assert not alive(f"sleep {seconds}.1")
    finally:
        for proc in alive(f"sleep {seconds}.1"):
            proc.kill()


def test_a_started_app_can_be_cancelled_before_its_task_is_cleaned_up(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.jarvis_agent.core.executor.START_SECONDS", 0.3)
    (tmp_path / "main.py").write_text("import time\ntime.sleep(60)\n")

    async def scenario():
        owner, executor = make(tmp_path)
        executor.projects = lambda: {"app": Path(tmp_path)}
        send = owner.send

        async def cancel_on_completion(raw):  # the requester reacts before this task has ended
            await send(raw)
            if json.loads(raw)["type"] == "task.completed":
                assert "t1" in executor.running_tasks
                assert executor.cancel("t1")

        owner.send = cancel_on_completion
        await executor.handle(owner, {"type": "task.dispatch", "task_id": "t1", "project": "app",
                                      "tool_name": "run_project_command", "arguments": {"purpose": "run"}})
        await asyncio.wait_for(executor.running_tasks["t1"], 10)
        assert executor.completed["t1"]["success"] and executor.completed["t1"]["result"]["running"]
        for _ in range(100):
            if not executor.apps:
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the app is still running")

    asyncio.run(scenario())
