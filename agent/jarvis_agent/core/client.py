"""
Device agent daemon for the optional JARVIS hub.

Registers (with a signed proof of its device key), keeps an authenticated
WebSocket open with jittered exponential backoff, streams live task output,
and executes only an explicit allowlist of tools, each re-checked by the local
SafetyManager and, when needed, the owner's approval through the hub.

The daemon never blocks its event loop: commands run as async subprocesses
that are killed on cancel, timeout or emergency stop.
"""

import asyncio
import json
import logging
import os
import platform
import random
import socket
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from agent.jarvis_agent.adapters.base_adapter import BaseOSAdapter
from agent.jarvis_agent.adapters.ubuntu_adapter import UbuntuComputeAdapter
from agent.jarvis_agent.adapters.wayland_adapter import WaylandEndeavourAdapter
from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.core.config import AgentConfig, get_agent_config
from security.identity import DeviceIdentity
from shared.constants import ActionType
from shared.protocols import registration_message
from shared.safety import RiskLevel, SafetyManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("JarvisAgent")

MAX_CONCURRENT_TASKS = 2
MAX_TASK_SECONDS = 3600
APPROVAL_TIMEOUT_SECONDS = 300
MAX_OUTPUT_CHUNK = 16_000


@dataclass(frozen=True)
class ToolSpec:
    action_type: ActionType
    required_args: tuple


# The only tools a hub may dispatch. Anything else is refused before any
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


def backoff_delay(attempt: int, base: float = 1.0, cap: float = 60.0) -> float:
    """Full-jitter exponential backoff: uniform(0, min(cap, base * 2^attempt))."""
    return random.uniform(0, min(cap, base * (2 ** min(attempt, 16))))


def _local_ip() -> str:
    """Best-effort local address; never raises (hostname may not resolve)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packets are sent for UDP connect
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class DeviceAgentDaemon:
    def __init__(self, config: Optional[AgentConfig] = None, identity: Optional[DeviceIdentity] = None):
        self.config = config or get_agent_config()
        self.adapter: BaseOSAdapter = self._detect_adapter()
        key_dir = Path(os.getenv("JARVIS_KEY_DIR", Path.home() / ".config" / "jarvis" / "keys"))
        self.identity = identity or DeviceIdentity.load_or_create(key_dir, self.config.device_name)
        self.auth_token: Optional[str] = None
        self.running = False
        self.emergency_stopped = False
        self.pending_approvals: Dict[str, asyncio.Future] = {}
        self.running_tasks: Dict[str, asyncio.Task] = {}
        self._slots = asyncio.Semaphore(MAX_CONCURRENT_TASKS)
        self.safety = SafetyManager(mode="standard")

    def _detect_adapter(self) -> BaseOSAdapter:
        distro = platform.version().lower() + platform.release().lower()
        if "endeavour" in distro or "arch" in distro or os.getenv("WAYLAND_DISPLAY"):
            return WaylandEndeavourAdapter()
        return UbuntuComputeAdapter()

    # --- registration -------------------------------------------------------
    def _registration_payload(self) -> Dict[str, Any]:
        vitals = self.adapter.get_system_vitals()
        signed_at = time.time()
        message = registration_message(self.config.device_id, signed_at)
        return {
            "device_id": self.config.device_id,
            "name": self.config.device_name,
            "os_name": vitals["os_name"],
            "os_version": vitals["os_version"],
            "arch": vitals["arch"],
            "ip_address": _local_ip(),
            "cpu_cores": vitals["cpu_cores"],
            "ram_total_mb": vitals["ram_total_mb"],
            "has_gpu": vitals["has_gpu"],
            "gpu_name": vitals["gpu_name"],
            "disk_free_gb": vitals["disk_free_gb"],
            "capabilities": self.adapter.get_capabilities(),
            "cluster_secret": self.config.cluster_secret or "",
            "public_key": self.identity.signing_key,
            "signed_at": signed_at,
            "signature": self.identity.sign(message),
        }

    async def register(self) -> bool:
        """Register with the hub and receive a device token."""
        try:
            payload = await asyncio.to_thread(self._registration_payload)
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(f"{self.config.brain_url}/api/devices/register", json=payload)
        except Exception as e:  # noqa: BLE001 - network or adapter failure: retry later
            logger.error("Registration to %s failed: %s", self.config.brain_url, e)
            return False
        if resp.status_code == 200:
            self.auth_token = resp.json().get("auth_token")
            logger.info("Registered with hub as %s", self.config.device_id)
            return True
        logger.error("Registration rejected: %s - %s", resp.status_code, resp.text[:300])
        return False

    # --- main loop ----------------------------------------------------------
    async def run(self):
        """Main loop: reconnect forever with jittered exponential backoff."""
        self.running = True
        attempt = 0
        logger.info("Starting JARVIS device agent %s", self.config.device_id)
        while self.running:
            if not self.auth_token and not await self.register():
                await asyncio.sleep(backoff_delay(attempt))
                attempt += 1
                continue
            try:
                async with websockets.connect(
                    f"{self.config.brain_ws_url}?token={self.auth_token}", ping_interval=20, ping_timeout=20,
                    max_size=4 * 2**20,
                ) as ws:
                    logger.info("Connected to hub WebSocket.")
                    attempt = 0
                    heartbeat = asyncio.create_task(self._heartbeat_loop(ws))
                    receiver = asyncio.create_task(self._receiver_loop(ws))
                    _, pending = await asyncio.wait([heartbeat, receiver], return_when=asyncio.FIRST_COMPLETED)
                    for task in pending:
                        task.cancel()
            except InvalidStatus as e:
                # Handshake refused (expired/revoked token): register again for a fresh token.
                logger.warning("Hub refused the connection (%s); re-registering.", e.response.status_code)
                self.auth_token = None
            except ConnectionClosed as e:
                if e.rcvd is not None and e.rcvd.code == 1008:
                    self.auth_token = None
                logger.warning("WebSocket closed: %s", e)
            except (OSError, asyncio.TimeoutError) as e:
                logger.warning("Hub unreachable: %s", e)
            except Exception as e:  # noqa: BLE001
                logger.exception("Unexpected error in agent loop: %s", e)
            if self.running:
                delay = backoff_delay(attempt)
                attempt += 1
                logger.info("Reconnecting in %.1fs", delay)
                await asyncio.sleep(delay)

    async def _heartbeat_loop(self, ws):
        while self.running:
            vitals = await asyncio.to_thread(self.adapter.get_system_vitals)
            try:
                await ws.send(json.dumps({
                    "type": "device.heartbeat",
                    "device_id": self.config.device_id,
                    "timestamp": time.time(),
                    "metrics": {
                        "cpu_percent": vitals["cpu_percent"],
                        "ram_used_mb": vitals["ram_used_mb"],
                        "gpu_util_percent": None,
                        "disk_free_gb": vitals["disk_free_gb"],
                        "active_workloads": len(self.running_tasks),
                    },
                }))
            except ConnectionClosed:
                return
            await asyncio.sleep(self.config.heartbeat_interval_seconds)

    async def _receiver_loop(self, ws):
        async for raw_msg in ws:
            try:
                data = json.loads(raw_msg)
            except ValueError:
                logger.warning("Ignoring malformed message from hub")
                continue
            if isinstance(data, dict):
                await self.handle_hub_message(ws, data)

    async def handle_hub_message(self, ws, data: Dict[str, Any]) -> None:
        msg_type = data.get("type")
        if msg_type == "task.dispatch":
            task_id = str(data.get("task_id") or "")
            if not task_id or task_id in self.running_tasks:
                return  # duplicate dispatch: never run the same task twice
            task = asyncio.create_task(self._run_task(ws, data))
            self.running_tasks[task_id] = task
            task.add_done_callback(lambda _t, tid=task_id: self.running_tasks.pop(tid, None))
        elif msg_type == "approval.resolved":
            fut = self.pending_approvals.get(str(data.get("approval_id")))
            if fut is not None and not fut.done():
                fut.set_result(bool(data.get("approved", False)))
        elif msg_type == "task.cancel":
            task = self.running_tasks.get(str(data.get("task_id")))
            if task:
                task.cancel()
        elif msg_type == "agent.emergency_stop":
            self.emergency_stop()
        elif msg_type == "agent.resume":
            self.emergency_stopped = False
            logger.warning("Emergency stop lifted by the owner.")
        elif msg_type == "error":
            logger.warning("Hub error [%s]: %s", data.get("code"), data.get("message"))

    def emergency_stop(self) -> None:
        self.emergency_stopped = True
        for task in list(self.running_tasks.values()):
            task.cancel()
        for fut in self.pending_approvals.values():
            if not fut.done():
                fut.set_result(False)
        logger.warning("EMERGENCY STOP: all tasks cancelled; new tasks refused until resumed.")

    # --- task execution -----------------------------------------------------
    async def _complete(self, ws, task_id: str, success: bool, result=None, error: Optional[str] = None):
        try:
            await ws.send(json.dumps({"type": "task.completed", "task_id": task_id, "success": success,
                                      "result": result or {}, "error": error}))
        except ConnectionClosed:
            logger.warning("Could not report completion of %s (disconnected)", task_id)

    async def _run_task(self, ws, data: Dict[str, Any]) -> None:
        task_id = str(data["task_id"])
        try:
            if self.emergency_stopped:
                await self._complete(ws, task_id, False, error="Emergency stop is active on this device.")
                return
            async with self._slots:
                await asyncio.wait_for(self._execute_task(ws, data), timeout=MAX_TASK_SECONDS)
        except asyncio.CancelledError:
            await self._stream_output(ws, task_id, "stderr", "Task cancelled.\n")
            await self._complete(ws, task_id, False, error="cancelled")
        except asyncio.TimeoutError:
            await self._complete(ws, task_id, False, error=f"Task exceeded {MAX_TASK_SECONDS}s limit")
        except Exception as e:  # noqa: BLE001
            logger.exception("Task %s failed", task_id)
            await self._complete(ws, task_id, False, error=str(e))

    async def _execute_task(self, ws, data: Dict[str, Any]) -> None:
        task_id = str(data["task_id"])
        tool_name = data.get("tool_name")
        args = data.get("arguments") or {}
        problem = validate_dispatch(tool_name, args)
        if problem:
            await self._complete(ws, task_id, False, error=f"Rejected: {problem}")
            return

        await self._stream_output(ws, task_id, "stdout", f"[JARVIS] Starting task {task_id} ({tool_name})\n")
        risk, reason = self.safety.evaluate(tool_name, args, is_dangerous_flag=True)
        if risk == RiskLevel.BLOCKED:
            await self._complete(ws, task_id, False, error=f"Blocked by safety policy: {reason}")
            return
        if risk in (RiskLevel.CONFIRM, RiskLevel.CONFIRM_PIN):
            if not await self._request_approval(ws, task_id, tool_name, args, reason):
                await self._complete(ws, task_id, False, error="Declined, rejected by policy, or timed out.")
                return

        if tool_name == "run_and_fix_project":
            fixer = AutonomousFixer(project_path=args["project_path"])
            await self._stream_output(ws, task_id, "stdout", f"Running autonomous debugger on {args['project_path']}\n")
            res = await asyncio.to_thread(fixer.fix_and_verify, command=args.get("command"), max_iterations=3,
                                          verbose=False)
            await self._complete(ws, task_id, bool(res.get("success")), result=res)
            return

        timeout = int(min(float(data.get("timeout_seconds") or 600), MAX_TASK_SECONDS))
        res = await self._run_shell(ws, task_id, args["command"], args.get("cwd"), timeout)
        await self._complete(ws, task_id, res["success"], result=res)

    async def _request_approval(self, ws, task_id: str, tool_name: str, args: Dict[str, Any], reason: str) -> bool:
        appr_id = f"appr-{uuid.uuid4().hex}"
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self.pending_approvals[appr_id] = fut
        try:
            await ws.send(json.dumps({
                "type": "approval.challenge",
                "approval_id": appr_id,
                "task_id": task_id,
                "action_type": DISPATCHABLE_TOOLS[tool_name].action_type.value,
                "tool_name": tool_name,
                "description": f"{tool_name} needs your approval: {reason}",
                "payload": args,
            }))
            await self._stream_output(ws, task_id, "stdout", f"Waiting for approval: {reason}\n")
            return await asyncio.wait_for(fut, timeout=APPROVAL_TIMEOUT_SECONDS)
        except (asyncio.TimeoutError, ConnectionClosed):
            return False
        finally:
            self.pending_approvals.pop(appr_id, None)

    async def _run_shell(self, ws, task_id: str, command: str, cwd: Optional[str], timeout: int) -> Dict[str, Any]:
        await self._stream_output(ws, task_id, "stdout", f"$ {command}\n")
        proc = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=cwd or str(self.config.work_dir if self.config.work_dir.exists() else Path.home()),
            start_new_session=True,
        )
        tails = {"stdout": [], "stderr": []}

        async def pump(stream, name):
            while True:
                line = await stream.readline()
                if not line:
                    return
                text = line.decode(errors="replace")
                tails[name] = (tails[name] + [text])[-200:]
                await self._stream_output(ws, task_id, name, text)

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

    async def _stream_output(self, ws, task_id: str, stream: str, content: str):
        try:
            await ws.send(json.dumps({"type": "task.output_stream", "task_id": task_id, "stream": stream,
                                      "content": content[:MAX_OUTPUT_CHUNK]}))
        except ConnectionClosed:
            pass
