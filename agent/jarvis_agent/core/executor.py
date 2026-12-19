"""Task executor shared by the hub client and the peer mesh.

One implementation of everything a device does with a task it was asked to
run, whoever asked: an explicit tool allowlist, local SafetyManager checks,
owner approval, a concurrency limit, duplicate-dispatch prevention, async
subprocesses with live output, process-group kill on cancel / timeout /
emergency stop.

The executor speaks the task message dialect of `shared.protocols`
(task.dispatch / task.cancel / approval.resolved / approval.rejected / agent.emergency_stop /
agent.resume in; task.output_stream / approval.challenge / task.completed out)
through a `Channel`: anything with `async send(raw_json: str)`. The hub client
passes its WebSocket; the mesh passes a channel that seals each message to the
requesting peer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from websockets.exceptions import ConnectionClosed

from agent.jarvis_agent.core.ledger import TaskLedger
from shared.constants import ActionType
from shared.safety import RiskLevel, SafetyManager

logger = logging.getLogger("JarvisAgent.executor")

MAX_CONCURRENT_TASKS = 2
MAX_TASK_SECONDS = 3600
APPROVAL_TIMEOUT_SECONDS = 300
MAX_OUTPUT_CHUNK = 16_000
REMEMBERED_COMPLETIONS = 256
CLOCK_SKEW_SECONDS = 60
INTERRUPTED = "interrupted: this device restarted while the task was running; it was not run again"


class Channel(Protocol):
    async def send(self, raw: str) -> None:
        ...


class ChannelClosed(Exception):
    """Raised by a channel whose peer is gone; treated like a closed WebSocket."""


_SEND_ERRORS = (ConnectionClosed, ChannelClosed)


@dataclass(frozen=True)
class ToolSpec:
    action_type: ActionType
    required_args: tuple


# The only tools a requester may dispatch. Anything else is refused before any
# safety evaluation, so a tool name can never smuggle a shell command.
DISPATCHABLE_TOOLS: Dict[str, ToolSpec] = {
    "run_shell_command": ToolSpec(ActionType.SHELL_COMMAND, ("command",)),
    "run_and_fix_project": ToolSpec(ActionType.PROJECT_RUN, ("project_path",)),
}


def validate_dispatch(tool_name: Optional[str], args: Any) -> Optional[str]:
    """Return an error string if the dispatched task is not runnable, else None."""
    spec = DISPATCHABLE_TOOLS.get(tool_name or "")
    if spec is None:
        return f"tool '{tool_name}' is not dispatchable to this device"
    if not isinstance(args, dict):
        return "arguments must be an object"
    for name in spec.required_args:
        if not isinstance(args.get(name), str) or not args[name].strip():
            return f"missing argument '{name}'"
    return None


def _expired(data: Dict[str, Any]) -> bool:
    """The requester stopped waiting for this task (it was queued while we were offline)."""
    try:
        return float(data["expires_at"]) + CLOCK_SKEW_SECONDS < time.time()
    except (KeyError, TypeError, ValueError):
        return False


class TaskExecutor:
    def __init__(self, work_dir: Optional[Path] = None, safety: Optional[SafetyManager] = None,
                 ledger: Optional[TaskLedger] = None):
        self.work_dir = Path(work_dir) if work_dir else Path.home()
        self.safety = safety or SafetyManager(mode="standard")
        self.emergency_stopped = False
        self.pending_approvals: Dict[str, asyncio.Future] = {}
        self.running_tasks: Dict[str, asyncio.Task] = {}
        # task_id -> completion message, so a retried dispatch of a finished task
        # gets its original result instead of running again.
        self.completed: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.ledger = ledger  # the same knowledge across restarts
        self._slots: Optional[asyncio.Semaphore] = None

    @property
    def slots(self) -> asyncio.Semaphore:
        if self._slots is None:  # created lazily inside the running loop
            self._slots = asyncio.Semaphore(MAX_CONCURRENT_TASKS)
        return self._slots

    # --- inbound messages ---------------------------------------------------
    async def handle(self, channel: Channel, data: Dict[str, Any]) -> None:
        msg_type = data.get("type")
        if msg_type == "task.dispatch":
            task_id = str(data.get("task_id") or "")
            if not task_id or task_id in self.running_tasks:
                return  # duplicate dispatch: never run the same task twice
            if task_id in self.completed:
                await self._send(channel, self.completed[task_id])
                return
            if self.ledger is not None:
                state, completion = self.ledger.get(task_id)
                if state == "completed" and completion:
                    await self._send(channel, completion)
                    return
                if state == "executing":
                    await self._complete(channel, task_id, False, error=INTERRUPTED)
                    return
            if _expired(data):
                await self._complete(channel, task_id, False, error="expired before it could start")
                return
            if self.ledger is not None:
                self.ledger.mark(task_id, "accepted")
            task = asyncio.create_task(self._run_task(channel, data))
            self.running_tasks[task_id] = task
            task.add_done_callback(lambda _t, tid=task_id: self.running_tasks.pop(tid, None))
        elif msg_type == "approval.resolved":
            self.resolve_approval(str(data.get("approval_id")), bool(data.get("approved", False)))
        elif msg_type == "approval.rejected":  # policy refused the challenge itself: no approval will come
            logger.warning("Approval %s rejected [%s]: %s", data.get("approval_id"), data.get("code"),
                           data.get("reason"))
            self.resolve_approval(str(data.get("approval_id")), False)
        elif msg_type == "task.cancel":
            self.cancel(str(data.get("task_id")))
        elif msg_type == "agent.emergency_stop":
            self.emergency_stop()
        elif msg_type == "agent.resume":
            self.resume()
        elif msg_type == "error":
            logger.warning("Requester error [%s]: %s", data.get("code"), data.get("message"))

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        fut = self.pending_approvals.get(approval_id)
        if fut is not None and not fut.done():
            fut.set_result(approved)
            return True
        return False

    def cancel(self, task_id: str) -> bool:
        task = self.running_tasks.get(task_id)
        if task:
            task.cancel()
            return True
        return False

    def emergency_stop(self) -> None:
        self.emergency_stopped = True
        for task in list(self.running_tasks.values()):
            task.cancel()
        for fut in self.pending_approvals.values():
            if not fut.done():
                fut.set_result(False)
        logger.warning("EMERGENCY STOP: all tasks cancelled; new tasks refused until resumed.")

    def resume(self) -> None:
        self.emergency_stopped = False
        logger.warning("Emergency stop lifted by the owner.")

    # --- execution ------------------------------------------------------------
    @staticmethod
    async def _send(channel: Channel, message: Dict[str, Any]) -> bool:
        try:
            await channel.send(json.dumps(message))
            return True
        except _SEND_ERRORS:
            return False

    async def _complete(self, channel: Channel, task_id: str, success: bool, result=None, error: Optional[str] = None):
        message = {"type": "task.completed", "task_id": task_id, "success": success,
                   "result": result or {}, "error": error}
        self.completed[task_id] = message
        if self.ledger is not None:
            self.ledger.mark(task_id, "completed", message)
        while len(self.completed) > REMEMBERED_COMPLETIONS:
            self.completed.popitem(last=False)
        if not await self._send(channel, message):
            logger.warning("Could not report completion of %s (disconnected)", task_id)

    async def _run_task(self, channel: Channel, data: Dict[str, Any]) -> None:
        task_id = str(data["task_id"])
        try:
            if self.emergency_stopped:
                await self._complete(channel, task_id, False, error="Emergency stop is active on this device.")
                return
            async with self.slots:
                await asyncio.wait_for(self._execute_task(channel, data), timeout=MAX_TASK_SECONDS)
        except asyncio.CancelledError:
            await self._stream_output(channel, task_id, "stderr", "Task cancelled.\n")
            await self._complete(channel, task_id, False, error="cancelled")
        except asyncio.TimeoutError:
            await self._complete(channel, task_id, False, error=f"Task exceeded {MAX_TASK_SECONDS}s limit")
        except Exception as e:  # noqa: BLE001
            logger.exception("Task %s failed", task_id)
            await self._complete(channel, task_id, False, error=str(e))

    async def _execute_task(self, channel: Channel, data: Dict[str, Any]) -> None:
        task_id = str(data["task_id"])
        tool_name = data.get("tool_name")
        args = data.get("arguments") or {}
        problem = validate_dispatch(tool_name, args)
        if problem:
            await self._complete(channel, task_id, False, error=f"Rejected: {problem}")
            return

        await self._stream_output(channel, task_id, "stdout", f"[JARVIS] Starting task {task_id} ({tool_name})\n")
        risk, reason = self.safety.evaluate(tool_name, args, is_dangerous_flag=True)
        if risk == RiskLevel.BLOCKED:
            await self._complete(channel, task_id, False, error=f"Blocked by safety policy: {reason}")
            return
        if risk in (RiskLevel.CONFIRM, RiskLevel.CONFIRM_PIN):
            if not await self._request_approval(channel, task_id, tool_name, args, reason, risk):
                await self._complete(channel, task_id, False, error="Declined, rejected by policy, or timed out.")
                return
            if _expired(data):
                await self._complete(channel, task_id, False, error="expired before it was approved")
                return

        if self.ledger is not None:
            self.ledger.mark(task_id, "executing")
        if tool_name == "run_and_fix_project":
            from agent.jarvis_agent.coding.fixer import AutonomousFixer

            fixer = AutonomousFixer(project_path=args["project_path"])
            await self._stream_output(channel, task_id, "stdout",
                                      f"Running autonomous debugger on {args['project_path']}\n")
            res = await asyncio.to_thread(fixer.fix_and_verify, command=args.get("command"), max_iterations=3,
                                          verbose=False)
            await self._complete(channel, task_id, bool(res.get("success")), result=res)
            return

        timeout = int(min(float(data.get("timeout_seconds") or 600), MAX_TASK_SECONDS))
        res = await self._run_shell(channel, task_id, args["command"], args.get("cwd"), timeout)
        await self._complete(channel, task_id, res["success"], result=res)

    async def _request_approval(self, channel: Channel, task_id: str, tool_name: str, args: Dict[str, Any],
                                reason: str, risk: RiskLevel = RiskLevel.CONFIRM) -> bool:
        appr_id = f"appr-{uuid.uuid4().hex}"
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self.pending_approvals[appr_id] = fut
        try:
            sent = await self._send(channel, {
                "type": "approval.challenge",
                "approval_id": appr_id,
                "task_id": task_id,
                "action_type": DISPATCHABLE_TOOLS[tool_name].action_type.value,
                "risk_level": risk.value,
                "tool_name": tool_name,
                "description": f"{tool_name} needs your approval: {reason}",
                "payload": args,
            })
            if not sent:
                return False
            await self._stream_output(channel, task_id, "stdout", f"Waiting for approval: {reason}\n")
            return await asyncio.wait_for(fut, timeout=APPROVAL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            return False
        finally:
            self.pending_approvals.pop(appr_id, None)

    async def _run_shell(self, channel: Channel, task_id: str, command: str, cwd: Optional[str],
                         timeout: int) -> Dict[str, Any]:
        await self._stream_output(channel, task_id, "stdout", f"$ {command}\n")
        proc = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=cwd or str(self.work_dir if self.work_dir.exists() else Path.home()),
            start_new_session=True,
        )
        tails: Dict[str, list] = {"stdout": [], "stderr": []}

        async def pump(stream, name):
            while True:
                line = await stream.readline()
                if not line:
                    return
                text = line.decode(errors="replace")
                tails[name] = (tails[name] + [text])[-200:]
                await self._stream_output(channel, task_id, name, text)

        try:
            await asyncio.wait_for(asyncio.gather(pump(proc.stdout, "stdout"), pump(proc.stderr, "stderr"),
                                                  proc.wait()), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            self._kill(proc)
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            return {"success": False, "exit_code": -1, "error": f"timed out after {timeout}s",
                    "stdout": "".join(tails["stdout"]), "stderr": "".join(tails["stderr"])}
        return {"success": proc.returncode == 0, "exit_code": proc.returncode,
                "stdout": "".join(tails["stdout"]), "stderr": "".join(tails["stderr"])}

    @staticmethod
    def _kill(proc) -> None:
        """Kill the whole process group so child processes (builds, servers) die too."""
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, 9)
            else:  # pragma: no cover - Windows
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass

    async def _stream_output(self, channel: Channel, task_id: str, stream: str, content: str):
        await self._send(channel, {"type": "task.output_stream", "task_id": task_id, "stream": stream,
                                   "content": content[:MAX_OUTPUT_CHUNK]})
