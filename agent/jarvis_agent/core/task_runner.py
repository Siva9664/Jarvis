"""
Per-task execution tracking on the device, so a task can be stopped by ID.

- Every dispatched task is registered by task ID while it is waiting for approval
  or running; `active_count` (sent as `active_workloads` in heartbeats) is the
  number of tracked tasks, i.e. what is actually executing or about to.
- Shell tasks run as an asyncio subprocess in their own session/process group.
  Stopping one sends SIGTERM to the group and every known descendant, waits a
  bounded grace period, then SIGKILLs whatever is left, and only reports STOPPED
  after verifying that the shell and every descendant seen have exited.
- A task waiting for approval is stopped by ending the wait; it never starts.
- The autonomous fixer (`run_and_fix_project`) runs LLM calls, file edits and
  nested commands in a thread and cannot be interrupted safely, so a stop is
  answered with CANNOT_INTERRUPT and the task reports its real result.
- Results of recently finished tasks are kept, so a stop that races a natural
  finish is answered with the real result (ALREADY_FINISHED), and a repeated
  dispatch of a known task ID is refused (no reruns).
"""

import asyncio
import json
import os
import signal
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

import psutil

from shared.constants import CancelOutcome

SIGTERM_GRACE_SECONDS = 5.0
SIGKILL_WAIT_SECONDS = 5.0
FINISHED_CACHE_SIZE = 200
MAX_CAPTURE_BYTES = 64 * 1024

OutputCallback = Callable[[str, str], Awaitable[None]]  # (stream, text)


@dataclass
class TrackedTask:
    task_id: str
    interruptible: bool = True
    state: str = "starting"  # starting | awaiting_approval | running
    proc: Optional[asyncio.subprocess.Process] = None
    cancel_requested: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    signalled: bool = False
    stop_result: Optional["asyncio.Task[Dict[str, Any]]"] = None


def _alive(pid: int) -> bool:
    """True if `pid` is running (a zombie counts as exited)."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _descendants(pid: int) -> List[int]:
    try:
        return [c.pid for c in psutil.Process(pid).children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def _signal_all(pgid: int, pids: Set[int], sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    for pid in pids:  # descendants that left the group (e.g. setsid) but are still known
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


async def _wait_gone(pids: Set[int], timeout: float) -> Set[int]:
    deadline = time.monotonic() + timeout
    while True:
        alive = {p for p in pids if _alive(p)}
        if not alive or time.monotonic() >= deadline:
            return alive
        await asyncio.sleep(0.05)


def _group_members(pgid: int) -> Set[int]:
    """Live processes in process group `pgid` (works even after the group leader exited)."""
    members = set()
    for proc in psutil.process_iter(["pid"]):
        try:
            if os.getpgid(proc.pid) == pgid and _alive(proc.pid):
                members.add(proc.pid)
        except (ProcessLookupError, PermissionError, psutil.Error):
            continue
    return members


async def terminate_process_tree(
    proc: Optional[asyncio.subprocess.Process] = None,
    grace: Optional[float] = None,
    kill_wait: Optional[float] = None,
    pgid: Optional[int] = None,
) -> Dict[str, Any]:
    """SIGTERM a task's process group + descendants, wait `grace`, SIGKILL leftovers, verify exit.

    Pass `proc` for a subprocess this agent started (it leads its own group), or
    only `pgid` for a group recorded by an earlier agent instance.
    Returns {"all_exited": bool, "pids": [...], "still_alive": [...], "returncode": int|None}.
    """
    grace = SIGTERM_GRACE_SECONDS if grace is None else grace
    kill_wait = SIGKILL_WAIT_SECONDS if kill_wait is None else kill_wait
    if pgid is None:
        assert proc is not None
        pgid = proc.pid  # started with start_new_session=True, so it leads its own group
    leader = proc.pid if proc is not None else pgid
    pids = {leader, *_descendants(leader), *_group_members(pgid)}
    pids = {p for p in pids if p == leader or _alive(p)}
    _signal_all(pgid, pids, signal.SIGTERM)
    alive = await _wait_gone(pids, grace)
    # Pick up children spawned during the grace period, too.
    pids |= {d for p in list(alive) for d in _descendants(p)} | _group_members(pgid)
    alive = {p for p in pids if _alive(p)}
    if alive:
        _signal_all(pgid, alive, signal.SIGKILL)
        alive = await _wait_gone(alive, kill_wait)
    if proc is not None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=kill_wait)  # reap our direct child
        except asyncio.TimeoutError:
            alive.add(proc.pid)
    alive |= _group_members(pgid)
    return {
        "all_exited": not alive,
        "pids": sorted(pids),
        "still_alive": sorted(alive),
        "returncode": proc.returncode if proc is not None else None,
    }


class RunningStateFile:
    """task_id -> {pgid, create_time} of shell tasks in flight, on disk (mode 600).

    Lets a restarted agent find and stop processes an earlier instance started
    (e.g. when not run under systemd, whose cgroup would kill them anyway).
    """

    def __init__(self, path: Optional[Path]):
        self.path = path

    def _load(self) -> Dict[str, Dict[str, float]]:
        if not self.path or not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self, data: Dict[str, Dict[str, float]]) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    def record(self, task_id: str, pid: int) -> None:
        data = self._load()
        try:
            created = psutil.Process(pid).create_time()
        except psutil.NoSuchProcess:
            return
        data[task_id] = {"pgid": pid, "create_time": created}
        self._save(data)

    def remove(self, task_id: str) -> None:
        data = self._load()
        if data.pop(task_id, None) is not None:
            self._save(data)

    def live_group(self, task_id: str) -> Optional[int]:
        """The task's process group if anything from it is still running, else None."""
        entry = self._load().get(task_id)
        if not entry:
            return None
        pgid = int(entry["pgid"])
        try:  # same leader still running? (guards against PID reuse)
            if abs(psutil.Process(pgid).create_time() - entry["create_time"]) < 0.01 and _alive(pgid):
                return pgid
        except psutil.NoSuchProcess:
            pass
        return pgid if _group_members(pgid) else None


class TaskTracker:
    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.running: Dict[str, TrackedTask] = {}
        self.finished: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.state = RunningStateFile(state_path)

    @property
    def active_count(self) -> int:
        return len(self.running)

    def known(self, task_id: str) -> bool:
        return task_id in self.running or task_id in self.finished

    def start(self, task_id: str, interruptible: bool = True) -> Optional[TrackedTask]:
        """Register a task. Returns None if this task ID is already running or finished (no rerun)."""
        if self.known(task_id):
            return None
        tracked = TrackedTask(task_id=task_id, interruptible=interruptible)
        self.running[task_id] = tracked
        return tracked

    def finish(self, task_id: str, record: Dict[str, Any]) -> None:
        self.state.remove(task_id)
        tracked = self.running.pop(task_id, None)
        self.finished[task_id] = record
        self.finished.move_to_end(task_id)
        while len(self.finished) > FINISHED_CACHE_SIZE:
            self.finished.popitem(last=False)
        if tracked:
            tracked.done.set()

    async def cancel(self, task_id: str) -> Dict[str, Any]:
        """Stop a task and report the verified outcome (a `task.cancel_ack` body without type/ids)."""
        tracked = self.running.get(task_id)
        if tracked is None:
            if task_id not in self.finished:
                orphan = await self._stop_orphan(task_id)
                if orphan is not None:
                    return orphan
            return self._outcome_for_finished(task_id)
        if tracked.stop_result is None:  # duplicate requests share one stop
            tracked.stop_result = asyncio.ensure_future(self._stop(tracked))
        return await asyncio.shield(tracked.stop_result)

    async def _stop_orphan(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Stop processes of this task left by an earlier agent instance, if any."""
        pgid = self.state.live_group(task_id)
        if pgid is None:
            self.state.remove(task_id)
            return None
        report = await terminate_process_tree(pgid=pgid)
        if not report["all_exited"]:
            return {"outcome": CancelOutcome.KILL_FAILED.value, "pids": report["pids"],
                    "detail": f"Processes from an earlier agent run survived SIGKILL: {report['still_alive']}."}
        self.state.remove(task_id)
        self.finished[task_id] = {"cancelled": True, "pids": report["pids"],
                                  "cancel_detail": "Stopped processes left by an earlier agent run."}
        return {"outcome": CancelOutcome.STOPPED.value, "pids": report["pids"],
                "detail": "Stopped processes left running by an earlier agent run (agent had restarted)."}

    def _outcome_for_finished(self, task_id: str) -> Dict[str, Any]:
        record = self.finished.get(task_id)
        if record is None:
            return {"outcome": CancelOutcome.NOT_RUNNING.value,
                    "detail": "This device has no record of the task and no process of it is running."}
        if record.get("cancelled"):
            return {"outcome": CancelOutcome.STOPPED.value, "detail": record.get("cancel_detail", "Stopped."),
                    "pids": record.get("pids", [])}
        return {
            "outcome": CancelOutcome.ALREADY_FINISHED.value,
            "detail": "The task had already finished on the device.",
            "success": record.get("success"),
            "result": record.get("result"),
            "error": record.get("error"),
        }

    async def _stop(self, tracked: TrackedTask) -> Dict[str, Any]:
        if not tracked.interruptible:
            return {"outcome": CancelOutcome.CANNOT_INTERRUPT.value,
                    "detail": "This runner (autonomous fixer) cannot be interrupted safely mid-step. "
                              "It keeps running and will report its real result."}
        proc = tracked.proc
        if proc is not None and proc.returncode is not None:
            # It ended on its own before the stop; report the real result once recorded.
            await tracked.done.wait()
            return self._outcome_for_finished(tracked.task_id)

        tracked.cancel_requested.set()
        report: Dict[str, Any] = {"all_exited": True, "pids": [], "still_alive": []}
        if proc is not None:
            tracked.signalled = True
            report = await terminate_process_tree(proc)
        try:
            # Covers a runner that spawned its process just after the stop and is now terminating it.
            await asyncio.wait_for(tracked.done.wait(), timeout=SIGTERM_GRACE_SECONDS + 2 * SIGKILL_WAIT_SECONDS)
        except asyncio.TimeoutError:
            return {"outcome": CancelOutcome.KILL_FAILED.value, "pids": report["pids"],
                    "detail": "Signals were sent but the task's runner did not finish."}
        if not report["all_exited"]:
            return {"outcome": CancelOutcome.KILL_FAILED.value, "pids": report["pids"],
                    "detail": f"Still running after SIGKILL: PIDs {report['still_alive']}."}
        record = self.finished.get(tracked.task_id, {})
        if not record.get("cancelled"):  # finished naturally while we were stopping
            return self._outcome_for_finished(tracked.task_id)
        pids = report["pids"] or record.get("pids", [])
        if not record.get("all_exited", True):
            return {"outcome": CancelOutcome.KILL_FAILED.value, "pids": pids,
                    "detail": "Some processes of the task were still running after SIGKILL."}
        return {"outcome": CancelOutcome.STOPPED.value, "pids": pids,
                "detail": record.get("cancel_detail", "Stopped.")}


async def run_shell(
    tracked: TrackedTask,
    command: str,
    on_output: OutputCallback,
    timeout: float = 300.0,
    cwd: Optional[str] = None,
    state: Optional[RunningStateFile] = None,
) -> Dict[str, Any]:
    """Run a shell command for a tracked task, streaming output.

    Returns the completion record. If the task was stopped, the record has
    cancelled=True and no result should be reported as a completion.
    """
    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,  # own process group: a stop can signal the whole tree
        cwd=cwd or os.getcwd(),
    )
    tracked.proc = proc
    tracked.state = "running"
    if state is not None:
        state.record(tracked.task_id, proc.pid)
    stop_report: Optional[Dict[str, Any]] = None
    if tracked.cancel_requested.is_set():  # stop arrived while the process was being spawned
        tracked.signalled = True
        stop_report = await terminate_process_tree(proc)
    captured = {"stdout": [], "stderr": []}
    sizes = {"stdout": 0, "stderr": 0}

    async def pump(stream_name: str, reader: asyncio.StreamReader) -> None:
        while True:
            line = await reader.readline()
            if not line:
                return
            text = line.decode(errors="replace")
            if sizes[stream_name] < MAX_CAPTURE_BYTES:
                captured[stream_name].append(text)
                sizes[stream_name] += len(text)
            await on_output(stream_name, text)

    pumps = asyncio.gather(pump("stdout", proc.stdout), pump("stderr", proc.stderr))
    timed_out = False
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        timed_out = True
        await terminate_process_tree(proc)
    try:
        await asyncio.wait_for(pumps, timeout=SIGKILL_WAIT_SECONDS)
    except asyncio.TimeoutError:
        pumps.cancel()  # a detached grandchild may still hold the pipe

    if tracked.signalled:
        pids = stop_report["pids"] if stop_report else [proc.pid]
        all_exited = stop_report["all_exited"] if stop_report else True
        return {"cancelled": True, "pids": pids, "all_exited": all_exited, "returncode": proc.returncode,
                "cancel_detail": f"Stopped on request; shell exited with {proc.returncode}."}
    stdout, stderr = "".join(captured["stdout"]).strip(), "".join(captured["stderr"]).strip()
    if timed_out:
        return {"success": False, "result": {"stdout": stdout, "stderr": stderr, "exit_code": -1},
                "error": f"Command timed out after {int(timeout)} seconds"}
    result = {"stdout": stdout, "stderr": stderr, "exit_code": proc.returncode, "success": proc.returncode == 0}
    return {"success": proc.returncode == 0, "result": result, "error": None}
