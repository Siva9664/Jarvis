"""Task executor shared by the hub client and the peer mesh.

One implementation of everything a device does with a task it was asked to
run, whoever asked: an explicit tool allowlist, the policy gate (`security.gate`),
owner approval, a concurrency limit, duplicate-dispatch prevention, async
subprocesses with live output, process-group kill on cancel / timeout /
emergency stop.

The executor speaks the task message dialect of `shared.protocols`
(task.dispatch / task.cancel / approval.answer / approval.rejected / agent.emergency_stop /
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
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Protocol, Tuple

from pydantic import ValidationError
from websockets.exceptions import ConnectionClosed

from agent.jarvis_agent.coding.app_status import app_status
from agent.jarvis_agent.coding.process import child_env, kill_tree
from agent.jarvis_agent.coding.project_tools import PROJECT_TOOLS, START_SECONDS, complete_arguments, explain_failure
from agent.jarvis_agent.coding.project_tools import run as run_project_tool
from agent.jarvis_agent.coding.sandbox import Prepared, Rules, prepare
from agent.jarvis_agent.coding.workspace import WorkspaceError, Workspaces
from agent.jarvis_agent.core.ledger import TaskLedger
from agent.jarvis_agent.tools.system_tools import launch
from security.gate import Grant, PolicyDenied, PolicyGate
from security.identity import PublicIdentity
from security.policy import Action, Origin
from shared.constants import ActionType, RiskLevel
from shared.protocols import ApprovalRequest, ApprovalResponse

logger = logging.getLogger("JarvisAgent.executor")

MAX_CONCURRENT_TASKS = 2
FIX_ITERATIONS = 3
MAX_TASK_SECONDS = 3600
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
    "run_project_command": ToolSpec(ActionType.PROJECT_RUN, ("command", "cwd")),
    "start_fix": ToolSpec(ActionType.PROJECT_RUN, ("project_path",)),
    "finish_fix": ToolSpec(ActionType.PROJECT_RUN, ("workspace",)),
    "app_status": ToolSpec(ActionType.READ_INFO, ("project_path",)),
    "inspect_project": ToolSpec(ActionType.FILE_READ, ("directory_path",)),
    "read_project_file": ToolSpec(ActionType.FILE_READ, ("file_path",)),
    "write_project_file": ToolSpec(ActionType.FILE_WRITE, ("file_path", "diff")),
    "open_application": ToolSpec(ActionType.GUI_ACTION, ("app_or_path",)),
}


FILE_TOOLS = {"start_fix", "finish_fix", "inspect_project", "read_project_file", "write_project_file"}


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
    def __init__(self, work_dir: Optional[Path] = None, gate: Optional[PolicyGate] = None,
                 ledger: Optional[TaskLedger] = None, workspaces: Optional[Path] = None):
        self.work_dir = Path(work_dir) if work_dir else Path.home()
        self.gate = gate or PolicyGate()
        # Shows an approval on this device's own screen (set by the node); called with every challenge.
        self.on_challenge: Optional[Callable[[ApprovalRequest], None]] = None
        self.on_challenge_closed: Optional[Callable[[str], None]] = None  # answered, timed out or cancelled
        self.project_rules: Callable[[Path], Rules] = lambda folder: Rules()  # what the owner allows a project's tests
        self.projects: Optional[Callable[[], Dict[str, Path]]] = None  # project name -> folder on this device
        self._hub_approvals: set = set()  # approvals the hub may answer: only those of its own tasks
        self.hub: Optional[PublicIdentity] = None  # whose signature such an answer must carry
        self.workspaces = Workspaces(workspaces, self.gate)
        self.emergency_stopped = False
        self.pending_approvals: Dict[str, asyncio.Future] = {}
        self._requests: Dict[str, ApprovalRequest] = {}
        self._waiting_tasks: Dict[str, str] = {}  # approval id -> task id
        self.closing = False  # this device is stopping: tasks end without being reported as finished
        self.running_tasks: Dict[str, asyncio.Task] = {}
        self.apps: Dict[str, Any] = {}  # task_id -> process of a project that was started and is still running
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
            if not task_id:
                return
            if task_id in self.running_tasks:  # never run the same task twice
                for approval_id, waiting in list(self._waiting_tasks.items()):
                    if waiting == task_id and approval_id in self._requests:  # the requester restarted: ask it again
                        await self._send(channel, self._challenge(task_id, self._requests[approval_id]))
                return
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
        elif msg_type == "approval.answer":
            await self._hub_answer(channel, data)
        elif msg_type == "approval.rejected":  # policy refused the challenge itself: no approval will come
            logger.warning("Approval %s rejected [%s]: %s", data.get("approval_id"), data.get("code"),
                           data.get("reason"))
            if str(data.get("approval_id")) in self._hub_approvals:
                self._settle(str(data.get("approval_id")), False)
        elif msg_type == "task.cancel":
            self.cancel(str(data.get("task_id")))
        elif msg_type == "agent.emergency_stop":
            self.emergency_stop()
        elif msg_type == "agent.resume":
            self.resume()
        elif msg_type == "error":
            logger.warning("Requester error [%s]: %s", data.get("code"), data.get("message"))

    async def answer(self, signer: PublicIdentity, response: ApprovalResponse) -> Tuple[bool, str]:
        """An approval answer signed by a device that may approve. Returns (accepted, why not)."""
        ok, problem = await asyncio.to_thread(self.gate.accept, response, signer)  # the PIN check is slow on purpose
        if ok:
            self._settle(response.approval_id, response.approved)
        return ok, problem

    async def _hub_answer(self, channel: Channel, data: Dict[str, Any]) -> None:
        """The owner answered on the hub's dashboard: checked like an answer from any other device."""
        try:
            response = ApprovalResponse.model_validate(data.get("response"))
        except ValidationError:
            logger.warning("Ignoring a malformed approval answer from the hub")
            return
        if response.approval_id not in self._hub_approvals:
            ok, problem = False, "no such open approval (already answered or expired)"
        elif self.hub is None:
            ok, problem = False, "this device does not know the hub's key"
        else:
            ok, problem = await self.answer(self.hub, response)
        if not ok:
            logger.warning("Hub approval %s refused: %s", response.approval_id, problem)
        await self._send(channel, {"type": "approval.result", "approval_id": response.approval_id, "accepted": ok,
                                   "reason": problem, "open": not ok and response.approval_id in self._hub_approvals})

    def open_request(self, approval_id: str) -> Optional[ApprovalRequest]:
        return self._requests.get(approval_id)

    def _settle(self, approval_id: str, approved: bool) -> bool:
        fut = self.pending_approvals.get(approval_id)
        if fut is not None and not fut.done():
            fut.set_result(approved)
            return True
        return False

    def state_of(self, task_id: str) -> Dict[str, Any]:
        """What became of a task (see `shared.protocols.TaskState`)."""
        state, completion = self.ledger.get(task_id) if self.ledger is not None else (None, None)
        completion = self.completed.get(task_id) or completion
        if completion:
            state, completion = "completed", {k: completion.get(k) for k in ("success", "result", "error")}
        elif task_id in self.running_tasks:
            state = "running"
        return {"state": state or "unknown", "completion": completion, "app_running": task_id in self.apps,
                "known_for": self.ledger.known_for() if self.ledger is not None else 0.0}

    def cancel(self, task_id: str) -> bool:
        task, app = self.running_tasks.get(task_id), self.apps.get(task_id)
        if app is not None:  # checked first: its task may have reported "started" and not have ended yet
            kill_tree(app.pid)
        if task and task_id not in self.completed:
            task.cancel()
        return bool(task or app)

    def emergency_stop(self) -> None:
        self.emergency_stopped = True
        self.gate.stopped.set()  # also stops steps of a running tool
        for task in list(self.running_tasks.values()):
            task.cancel()
        for app in list(self.apps.values()):
            kill_tree(app.pid)
        for fut in self.pending_approvals.values():
            if not fut.done() and not self.closing:  # stopping is not a refusal: the plan asks again afterwards
                fut.set_result(False)
        logger.warning("EMERGENCY STOP: all tasks cancelled; new tasks refused until resumed.")

    def resume(self) -> None:
        self.emergency_stopped = False
        self.gate.stopped.clear()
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
            if self.closing:
                return  # the ledger keeps how far it got, for when this device is back
            await self._stream_output(channel, task_id, "stderr", "Task cancelled.\n")
            await self._complete(channel, task_id, False, error="cancelled")
        except asyncio.TimeoutError:
            await self._complete(channel, task_id, False, error=f"Task exceeded {MAX_TASK_SECONDS}s limit")
        except Exception as e:  # noqa: BLE001
            logger.exception("Task %s failed", task_id)
            await self._complete(channel, task_id, False, error=str(e))

    async def _execute_task(self, channel: Channel, data: Dict[str, Any]) -> None:
        task_id = str(data["task_id"])
        steps = data.get("steps") or [{"tool": data.get("tool_name"), "arguments": data.get("arguments") or {}}]
        try:
            steps = [(s["tool"], await asyncio.to_thread(self._in_project, data.get("project"), s["tool"],
                                                         s["arguments"])) for s in steps]
        except ValueError as exc:
            await self._complete(channel, task_id, False, error=f"Rejected: {exc}")
            return
        allowed = data.get("permissions")
        for tool, args in steps:  # check the whole task before the first step runs
            problem = validate_dispatch(tool, args)
            if problem is None and allowed is not None and self.gate.engine.tools.get(tool) not in allowed:
                problem = f"the request does not permit '{tool}'"
            if problem:
                await self._complete(channel, task_id, False, error=f"Rejected: {problem}")
                return
        names = ", ".join(tool for tool, _ in steps)
        await self._stream_output(channel, task_id, "stdout", f"[JARVIS] Starting task {task_id} ({names})\n")
        done = []
        for tool, args in steps:
            try:
                res = await self._run_step(channel, task_id, data, tool, args)
            except (PolicyDenied, WorkspaceError) as exc:
                res = {"success": False, "error": str(exc)}
            done.append({"tool": tool, "success": bool(res.get("success")), "result": res})
            if not done[-1]["success"]:
                break
        ok = done[-1]["success"]
        not_run = isinstance(res.get("error"), str) and "exit_code" not in res
        await self._complete(channel, task_id, ok, error=res["error"] if not ok and not_run else None,
                             result=res if len(steps) == 1 else {"steps": done, "planned": len(steps)})

    def _in_project(self, project: Optional[str], tool: str, args: Any) -> Any:
        """Fill in where a named project lives on this device. The requester only knows its name."""
        if tool in PROJECT_TOOLS:
            root = (self.projects() if self.projects else {}).get(project or "")
            if root is None:
                raise ValueError(f"project '{project}' is not known on this device")
            return complete_arguments(tool, args if isinstance(args, dict) else {}, root, self.workspaces)
        if project is None or not isinstance(args, dict):
            return args
        path = (self.projects() if self.projects else {}).get(project)
        if path is None:
            raise ValueError(f"project '{project}' is not known on this device")
        key = "project_path" if tool == "run_and_fix_project" else "cwd"
        return {key: str(path), **args}

    async def _run_step(self, channel: Channel, task_id: str, data: Dict[str, Any], tool_name: str,
                        args: Dict[str, Any]) -> Dict[str, Any]:
        """One step, through the policy gate. Raises PolicyDenied when it was not allowed."""
        if tool_name == "run_and_fix_project":
            # so the owner sees the command that will really run
            args = await asyncio.to_thread(self._complete_fix_arguments, args)
        peer = getattr(channel, "peer_id", None)
        # The channel says whether the requester is one of the owner's approving devices; a request may also
        # declare itself untrusted, but never the opposite.
        trusted = getattr(channel, "owner_device", True) and data.get("origin", Origin.OWNER.value) == Origin.OWNER.value
        action = Action(tool_name, args, self._wire_id(channel, task_id),
                        Origin.OWNER if trusted else Origin.UNTRUSTED, peer or "hub")
        grant = await self._authorize(channel, task_id, action)
        if _expired(data):
            raise PolicyDenied("expired before it was approved")

        with grant.use(tool_name, args) as running:
            if self.ledger is not None:
                self.ledger.mark(task_id, "executing")
            if tool_name == "run_and_fix_project":
                await self._stream_output(channel, task_id, "stdout",
                                          f"Running autonomous debugger on {args['project_path']}\n")
                res = await self._run_fixer(channel, task_id, grant)
            elif tool_name == "app_status":
                res = await asyncio.to_thread(self._app_status, Path(args["project_path"]))
            elif tool_name in FILE_TOOLS:
                try:
                    res = await asyncio.to_thread(run_project_tool, tool_name, args, self.workspaces)
                except (OSError, ValueError) as exc:
                    res = {"success": False, "error": str(exc)}
            elif tool_name == "open_application":
                res = await asyncio.to_thread(launch, args["app_or_path"])
            else:
                timeout = int(min(float(data.get("timeout_seconds") or 600), MAX_TASK_SECONDS))
                starting = args.get("purpose") == "run" and tool_name == "run_project_command"
                box = None
                if tool_name == "run_project_command":
                    box = await asyncio.to_thread(self._sandbox, args, timeout)
                res = await self._run_shell(channel, task_id, args["command"], args.get("cwd"), timeout,
                                            START_SECONDS if starting else None, box)
                if box is not None:
                    res["command"], res["isolation"] = args["command"], box.about
                    if args.get("purpose") == "test":
                        self.workspaces.tested(Path(args["cwd"]), res.get("exit_code") == 0)
                    res["failure"] = await asyncio.to_thread(explain_failure, args["cwd"], res)
            running.result(bool(res.get("success")), {k: res[k] for k in ("exit_code", "error") if res.get(k)})
        return res

    def _sandbox(self, args: Dict[str, Any], timeout: float) -> Prepared:
        cwd = Path(args["cwd"])
        owner_path = self.gate.engine.workspaces.get(cwd.resolve(), cwd)  # a copy on a fix branch has its project's rules
        return prepare(args["command"], cwd, purpose=args.get("purpose") or "test",
                       rules=self.project_rules(owner_path), timeout=timeout)

    def _app_status(self, root: Path) -> Dict[str, Any]:
        copies = [w for w, project in list(self.gate.engine.workspaces.items()) if Path(project) == root]
        inner = [p for p in (self.projects() if self.projects else {}).values() if root in p.resolve().parents]
        return app_status([root, *copies], inner, [app.pid for app in list(self.apps.values())])

    @staticmethod
    def _wire_id(channel: Channel, task_id: str) -> str:
        """The task id as the requester knows it; the mesh prefixes it with the requesting device."""
        return task_id.removeprefix(getattr(channel, "prefix", ""))

    def _complete_fix_arguments(self, args: Dict[str, Any]) -> Dict[str, Any]:
        from agent.jarvis_agent.coding.runner import ProjectRunner

        path = str(Path(args["project_path"]).expanduser().resolve())
        command = args.get("command") or ProjectRunner(path).detect_project_type().get("default_command")
        return {"project_path": path, "command": command, "max_iterations": FIX_ITERATIONS,
                "uncommitted": self.workspaces.check(Path(path))}

    async def _run_fixer(self, channel: Channel, task_id: str, grant: Grant) -> Dict[str, Any]:
        from agent.jarvis_agent.coding.fixer import AutonomousFixer

        loop, stop = asyncio.get_running_loop(), threading.Event()
        waiting: list = []

        def authorize(action: Action) -> Grant:  # called from the worker thread, for every patch
            if stop.is_set():
                raise InterruptedError("stopped")
            waiting[:] = [asyncio.run_coroutine_threadsafe(self._authorize(channel, task_id, action), loop)]
            granted = waiting[0].result()
            if stop.is_set():  # approved a moment after the task was cancelled
                raise InterruptedError("stopped")
            return granted

        args = grant.action.arguments
        fixer = AutonomousFixer(project_path=args["project_path"], perform=self.gate.performer(grant, authorize),
                                stop=stop, workspaces=self.workspaces,
                                rules=self.project_rules(Path(args["project_path"])))
        try:
            return await asyncio.to_thread(fixer.fix_and_verify, command=args["command"],
                                           max_iterations=FIX_ITERATIONS, verbose=False,
                                           uncommitted=args["uncommitted"])
        finally:
            stop.set()  # cancelled: the thread ends, its running command is killed, open approvals are withdrawn
            for future in waiting:
                future.cancel()

    async def _authorize(self, channel: Channel, task_id: str, action: Action) -> Grant:
        """Policy decision and, when needed, the owner's approval. Raises PolicyDenied."""
        decision = self.gate.decide(action)
        if decision.risk in (RiskLevel.SAFE, RiskLevel.BLOCKED):
            return self.gate.grant(action, decision)
        request = self.gate.challenge(action, decision)
        try:
            await self._request_approval(channel, task_id, request, decision.reason)
            return self.gate.grant(action, decision, request.approval_id)
        finally:
            self.gate.close(request.approval_id)

    @staticmethod
    def _challenge(task_id: str, request: ApprovalRequest) -> Dict[str, Any]:
        return {"type": "approval.challenge", **request.model_dump(mode="json"), "task_id": task_id,
                "expires_in_seconds": max(0, int(request.expires_at - time.time()))}

    async def _request_approval(self, channel: Channel, task_id: str, request: ApprovalRequest, reason: str) -> bool:
        """Show the request on the owner's screens and wait for the first valid answer."""
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        approval_id = request.approval_id
        self.pending_approvals[approval_id] = fut
        self._requests[approval_id] = request
        self._waiting_tasks[approval_id] = task_id
        from_hub = getattr(channel, "peer_id", None) is None
        if from_hub:
            self._hub_approvals.add(approval_id)
        approved = False
        spec = DISPATCHABLE_TOOLS.get(request.tool_name)
        request.action_type = (spec.action_type if spec else ActionType.FILE_WRITE).value
        try:
            if self.on_challenge is not None:
                self.on_challenge(request)
            sent = await self._send(channel, self._challenge(task_id, request))
            if not sent and self.on_challenge is None:
                return False
            await self._stream_output(channel, task_id, "stdout", f"Waiting for approval: {reason}\n")
            approved = await asyncio.wait_for(fut, timeout=max(0.0, request.expires_at - time.time()))
            return approved
        except asyncio.TimeoutError:
            return False
        finally:
            self.pending_approvals.pop(approval_id, None)
            self._requests.pop(approval_id, None)
            self._waiting_tasks.pop(approval_id, None)
            self._hub_approvals.discard(approval_id)
            if self.on_challenge_closed is not None:
                self.on_challenge_closed(approval_id)
            if from_hub:  # also answered here, expired or cancelled: the dashboard must not keep showing it
                await self._send(channel, {"type": "approval.closed", "approval_id": approval_id, "approved": approved})

    @staticmethod
    async def _launch(command: str, cwd: str, box: Optional[Prepared] = None) -> asyncio.subprocess.Process:
        how: Dict[str, Any] = {"stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE, "cwd": cwd,
                               "start_new_session": True, "env": box.env if box else child_env()}
        if box is not None and os.name == "posix":
            start = asyncio.create_subprocess_exec(*box.argv, **how)
        else:
            start = asyncio.create_subprocess_shell(command, **how)
        creating = asyncio.ensure_future(start)
        try:
            return await asyncio.shield(creating)
        except asyncio.CancelledError:
            # asyncio would end only the shell, not what the shell has started
            creating.add_done_callback(lambda f: f.cancelled() or f.exception() or kill_tree(f.result().pid))
            await asyncio.wait([creating])
            raise

    async def _run_shell(self, channel: Channel, task_id: str, command: str, cwd: Optional[str],
                         timeout: int, started_after: Optional[float] = None,
                         box: Optional[Prepared] = None) -> Dict[str, Any]:
        """`started_after`: a program still running after this many seconds is left running and reported as started.
        It ends with `cancel(task_id)`, an emergency stop, or when this node stops."""
        await self._stream_output(channel, task_id, "stdout", f"$ {command}\n")
        if box is not None and box.about.get("warning"):
            await self._stream_output(channel, task_id, "stderr", f"Warning: {box.about['warning']}\n")
        proc = await self._launch(command, cwd or str(self.work_dir if self.work_dir.exists() else Path.home()), box)
        tails: Dict[str, list] = {"stdout": [], "stderr": []}

        async def pump(stream, name):
            while True:
                line = await stream.readline()
                if not line:
                    return
                text = line.decode(errors="replace")
                tails[name] = (tails[name] + [text])[-200:]
                await self._stream_output(channel, task_id, name, text)

        finished = asyncio.gather(pump(proc.stdout, "stdout"), pump(proc.stderr, "stderr"), proc.wait())
        try:
            if started_after is not None:
                await asyncio.wait([finished], timeout=started_after)
                if not finished.done():
                    self.apps[task_id] = proc
                    space = self.workspaces.started(Path(cwd)) if cwd else None

                    def ended(f: asyncio.Future) -> None:
                        self.apps.pop(task_id, None)
                        _ = f.cancelled() or f.exception()
                        if space:  # the copy of the fix branch it ran in is no longer needed
                            asyncio.get_running_loop().run_in_executor(None, self.workspaces.ended, space)
                    finished.add_done_callback(ended)
                    return {"success": True, "running": True, "pid": proc.pid, "exit_code": None,
                            "stdout": "".join(tails["stdout"]), "stderr": "".join(tails["stderr"])}
            await asyncio.wait_for(finished, timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            kill_tree(proc.pid)
            finished.cancel()
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            return {"success": False, "exit_code": -1, "error": f"timed out after {timeout}s",
                    "stdout": "".join(tails["stdout"]), "stderr": "".join(tails["stderr"])}
        return {"success": proc.returncode == 0, "exit_code": proc.returncode,
                "stdout": "".join(tails["stdout"]), "stderr": "".join(tails["stderr"])}

    async def _stream_output(self, channel: Channel, task_id: str, stream: str, content: str):
        await self._send(channel, {"type": "task.output_stream", "task_id": task_id, "stream": stream,
                                   "content": content[:MAX_OUTPUT_CHUNK]})
