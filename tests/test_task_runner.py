"""Agent-side stop: tracked tasks, process-tree termination and verified exit (real processes)."""

import asyncio
import json
import time

import psutil
import pytest

from agent.jarvis_agent.core import task_runner
from agent.jarvis_agent.core.client import DeviceAgentDaemon
from agent.jarvis_agent.core.task_runner import TaskTracker, run_shell
from shared.constants import CancelOutcome


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


async def _noop_output(stream, text):
    return None


async def _start_shell(tracker: TaskTracker, task_id: str, command: str):
    tracked = tracker.start(task_id)

    async def runner():
        record = await run_shell(tracked, command, _noop_output, timeout=120)
        tracker.finish(task_id, record)
        return record

    job = asyncio.ensure_future(runner())
    for _ in range(100):  # wait until the shell is up
        if tracked.proc is not None:
            break
        await asyncio.sleep(0.02)
    return tracked, job


async def _children(pid: int, at_least: int):
    for _ in range(100):
        kids = psutil.Process(pid).children(recursive=True)
        if len(kids) >= at_least:
            return [k.pid for k in kids]
        await asyncio.sleep(0.02)
    raise AssertionError("children did not start")


def test_stop_running_command_verifies_exit():
    async def scenario():
        tracker = TaskTracker()
        tracked, job = await _start_shell(tracker, "t-normal", "sleep 60")
        assert tracker.active_count == 1
        pid = tracked.proc.pid
        started = time.monotonic()
        ack = await tracker.cancel("t-normal")
        record = await job
        assert ack["outcome"] == CancelOutcome.STOPPED.value
        assert pid in ack["pids"] and not _alive(pid)
        assert time.monotonic() - started < task_runner.SIGTERM_GRACE_SECONDS
        assert record["cancelled"] is True
        assert tracker.active_count == 0

    asyncio.run(scenario())


def test_stop_kills_child_processes():
    async def scenario():
        tracker = TaskTracker()
        tracked, job = await _start_shell(tracker, "t-child", "sleep 60 & sleep 61 & wait")
        kids = await _children(tracked.proc.pid, 2)
        ack = await tracker.cancel("t-child")
        await job
        assert ack["outcome"] == CancelOutcome.STOPPED.value
        assert set(kids) <= set(ack["pids"])
        assert not any(_alive(p) for p in [tracked.proc.pid, *kids])

    asyncio.run(scenario())


def test_child_ignoring_sigterm_is_killed_after_grace(monkeypatch):
    monkeypatch.setattr(task_runner, "SIGTERM_GRACE_SECONDS", 0.5)

    async def scenario():
        tracker = TaskTracker()
        # SIGTERM is ignored by the shell and inherited by sleep, so only SIGKILL ends them.
        tracked, job = await _start_shell(tracker, "t-stubborn", "trap '' TERM; sleep 60; true")
        kids = await _children(tracked.proc.pid, 1)
        ack = await tracker.cancel("t-stubborn")
        await job
        assert ack["outcome"] == CancelOutcome.STOPPED.value
        assert not any(_alive(p) for p in [tracked.proc.pid, *kids])

    asyncio.run(scenario())


def test_child_that_left_the_process_group_is_killed():
    async def scenario():
        tracker = TaskTracker()
        tracked, job = await _start_shell(tracker, "t-setsid", "setsid sleep 60 & wait")
        kids = await _children(tracked.proc.pid, 1)
        ack = await tracker.cancel("t-setsid")
        await job
        assert ack["outcome"] == CancelOutcome.STOPPED.value
        assert not any(_alive(p) for p in kids)

    asyncio.run(scenario())


def test_repeated_stop_requests_share_one_stop():
    async def scenario():
        tracker = TaskTracker()
        tracked, job = await _start_shell(tracker, "t-dup", "sleep 60")
        first, second = await asyncio.gather(tracker.cancel("t-dup"), tracker.cancel("t-dup"))
        await job
        assert first == second and first["outcome"] == CancelOutcome.STOPPED.value
        # A stop after the fact (e.g. the hub re-sends after a reconnect) gets the same answer.
        third = await tracker.cancel("t-dup")
        assert third["outcome"] == CancelOutcome.STOPPED.value

    asyncio.run(scenario())


def test_task_that_finished_first_keeps_its_result():
    async def scenario():
        tracker = TaskTracker()
        tracked, job = await _start_shell(tracker, "t-race", "echo done")
        await job
        ack = await tracker.cancel("t-race")
        assert ack["outcome"] == CancelOutcome.ALREADY_FINISHED.value
        assert ack["success"] is True and ack["result"]["stdout"] == "done"

    asyncio.run(scenario())


def test_unknown_task_and_uninterruptible_runner():
    async def scenario():
        tracker = TaskTracker()
        assert (await tracker.cancel("nope"))["outcome"] == CancelOutcome.NOT_RUNNING.value
        tracker.start("t-fixer", interruptible=False)
        ack = await tracker.cancel("t-fixer")
        assert ack["outcome"] == CancelOutcome.CANNOT_INTERRUPT.value
        assert "cannot be interrupted" in ack["detail"]

    asyncio.run(scenario())


def test_known_task_id_is_never_started_twice():
    tracker = TaskTracker()
    assert tracker.start("t-once") is not None
    assert tracker.start("t-once") is None
    tracker.finish("t-once", {"success": True})
    assert tracker.start("t-once") is None


# --- Daemon: approval wait, late approval, outbox ------------------------------

class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    def types(self):
        return [m["type"] for m in self.sent]


def _dispatch(task_id, command="echo should-not-run > /dev/null"):
    return {"type": "task.dispatch", "task_id": task_id, "action_type": "SHELL_COMMAND",
            "tool_name": "run_shell_command", "arguments": {"command": command}}


def test_stop_during_approval_wait_and_late_approval_cannot_start_it():
    async def scenario():
        daemon = DeviceAgentDaemon()
        sock = FakeSocket()
        daemon.ws = sock
        job = asyncio.ensure_future(daemon._execute_task(_dispatch("task-appr01")))
        for _ in range(100):
            if "approval.challenge" in sock.types():
                break
            await asyncio.sleep(0.01)
        assert daemon.tracker.active_count == 1
        await daemon._cancel_task({"type": "task.cancel", "task_id": "task-appr01", "cancel_id": "c1"})
        await job
        ack = next(m for m in sock.sent if m["type"] == "task.cancel_ack")
        assert ack["outcome"] == CancelOutcome.STOPPED.value and "nothing was executed" in ack["detail"]
        assert ack["cancel_id"] == "c1"
        # The late approval finds no waiter; a re-dispatch of the same task is refused.
        await daemon._receiver_loop(_one_message({"type": "approval.resolved", "approval_id": "appr-appr01",
                                                 "approved": True}))
        await daemon._execute_task(_dispatch("task-appr01"))
        assert "task.completed" not in sock.types()
        assert not any("Executing shell" in m.get("content", "") for m in sock.sent)
        assert daemon.tracker.active_count == 0

    asyncio.run(scenario())


def _one_message(msg):
    class OneShot:
        def __aiter__(self):
            self._done = False
            return self

        async def __anext__(self):
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return json.dumps(msg)

    return OneShot()


def test_messages_sent_while_offline_are_flushed_in_order():
    async def scenario():
        daemon = DeviceAgentDaemon()
        await daemon._send({"type": "task.output_stream", "n": 1})
        await daemon._send({"type": "task.cancel_ack", "n": 2})
        assert len(daemon.outbox) == 2
        sock = FakeSocket()
        await daemon._attach(sock)
        await daemon._send({"type": "task.completed", "n": 3})
        assert [m["n"] for m in sock.sent] == [1, 2, 3]
        assert not daemon.outbox

    asyncio.run(scenario())


@pytest.mark.parametrize("timeout_cmd", ["sleep 5"])
def test_timeout_still_reports_a_result(timeout_cmd):
    async def scenario():
        tracker = TaskTracker()
        tracked = tracker.start("t-timeout")
        record = await run_shell(tracked, timeout_cmd, _noop_output, timeout=0.3)
        assert record["success"] is False and "timed out" in record["error"]
        assert not _alive(tracked.proc.pid)

    asyncio.run(scenario())


def test_restarted_agent_stops_processes_left_by_the_previous_run(tmp_path):
    state = tmp_path / "running_tasks.json"

    async def scenario():
        before = TaskTracker(state_path=state)  # the agent instance that started the task...
        tracked = before.start("t-orphan")
        job = asyncio.ensure_future(run_shell(tracked, "sleep 60 & sleep 60; wait", _noop_output,
                                              timeout=120, state=before.state))
        for _ in range(100):
            if tracked.proc is not None and len(psutil.Process(tracked.proc.pid).children()) >= 2:
                break
            await asyncio.sleep(0.02)
        pids = [tracked.proc.pid, *(c.pid for c in psutil.Process(tracked.proc.pid).children())]
        assert (state.stat().st_mode & 0o777) == 0o600

        after = TaskTracker(state_path=state)  # ...and a fresh one after a crash/restart
        ack = await after.cancel("t-orphan")
        assert ack["outcome"] == CancelOutcome.STOPPED.value and "earlier agent run" in ack["detail"]
        assert set(pids) <= set(ack["pids"])
        assert not any(_alive(p) for p in pids)
        assert "t-orphan" not in json.loads(state.read_text())
        # Asking again gets the same truthful answer, without touching anything.
        assert (await after.cancel("t-orphan"))["outcome"] == CancelOutcome.STOPPED.value
        await job

    asyncio.run(scenario())


def test_state_entry_for_a_finished_process_is_not_running(tmp_path):
    state = tmp_path / "running_tasks.json"

    async def scenario():
        proc = await asyncio.create_subprocess_shell("true", start_new_session=True)
        await proc.wait()
        state.write_text(json.dumps({"t-gone": {"pgid": proc.pid, "create_time": 1.0}}))
        ack = await TaskTracker(state_path=state).cancel("t-gone")
        assert ack["outcome"] == CancelOutcome.NOT_RUNNING.value
        assert json.loads(state.read_text()) == {}

    asyncio.run(scenario())
