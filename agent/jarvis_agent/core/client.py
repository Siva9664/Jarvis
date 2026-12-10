"""
Distributed Device Agent Daemon Client.
Handles registration, authenticated WebSocket connection, telemetry heartbeats,
task execution, and streaming logs back to Central Brain.
"""

import asyncio
import json
import logging
import os
import platform
import socket
from collections import deque
from typing import Any, Deque, Dict, Optional

import httpx
import websockets

from agent.jarvis_agent.adapters.base_adapter import BaseOSAdapter
from agent.jarvis_agent.adapters.ubuntu_adapter import UbuntuComputeAdapter
from agent.jarvis_agent.adapters.wayland_adapter import WaylandEndeavourAdapter
from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.core.config import AgentConfig, get_agent_config
from agent.jarvis_agent.core.task_runner import TaskTracker, TrackedTask, run_shell
from shared.safety import RiskLevel, SafetyManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("JarvisAgent")

OUTBOX_LIMIT = 5000
APPROVAL_TIMEOUT_SECONDS = 300
DEFAULT_TASK_TIMEOUT_SECONDS = 300

class DeviceAgentDaemon:
    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or get_agent_config()
        self.adapter: BaseOSAdapter = self._detect_adapter()
        self.auth_token: Optional[str] = None
        self.running = False
        self.pending_approvals: Dict[str, asyncio.Event] = {}
        self.approval_results: Dict[str, bool] = {}
        # Work tracked by task ID (running or awaiting approval); survives reconnects.
        self.tracker = TaskTracker(state_path=self.config.state_dir / "running_tasks.json")
        # Current hub socket (None while disconnected) and messages that could not be sent yet.
        self.ws: Optional[Any] = None
        self.outbox: Deque[str] = deque(maxlen=OUTBOX_LIMIT)
        self.safety = SafetyManager(mode="standard")

    def _detect_adapter(self) -> BaseOSAdapter:
        # Check system / distro
        distro = platform.version().lower() + platform.release().lower()
        if "endeavour" in distro or "arch" in distro or os.getenv("WAYLAND_DISPLAY"):
            return WaylandEndeavourAdapter()
        return UbuntuComputeAdapter()

    async def register(self) -> bool:
        """Registers device with Central Brain REST API and receives JWT token."""
        vitals = self.adapter.get_system_vitals()
        caps = self.adapter.get_capabilities()

        reg_payload = {
            "device_id": self.config.device_id,
            "name": self.config.device_name,
            "os_name": vitals["os_name"],
            "os_version": vitals["os_version"],
            "arch": vitals["arch"],
            "ip_address": socket.gethostbyname(socket.gethostname()) if socket.gethostname() else "127.0.0.1",
            "cpu_cores": vitals["cpu_cores"],
            "ram_total_mb": vitals["ram_total_mb"],
            "has_gpu": vitals["has_gpu"],
            "gpu_name": vitals["gpu_name"],
            "disk_free_gb": vitals["disk_free_gb"],
            "capabilities": caps,
            "cluster_secret": self.config.cluster_secret,
        }

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(f"{self.config.brain_url}/api/devices/register", json=reg_payload)
                if resp.status_code == 200:
                    data = resp.json()
                    self.auth_token = data.get("auth_token")
                    logger.info("Successfully registered with Central Brain. Device ID: %s", self.config.device_id)
                    return True
                else:
                    logger.error("Registration failed: %s - %s", resp.status_code, resp.text)
                    return False
        except Exception as e:
            logger.error("Connection error during registration to %s: %s", self.config.brain_url, str(e))
            return False

    async def run(self):
        """Main agent loop with automatic reconnect."""
        self.running = True
        logger.info("Starting Jarvis Device Agent on %s", self.config.device_id)

        while self.running:
            if not self.auth_token:
                registered = await self.register()
                if not registered:
                    await asyncio.sleep(self.config.reconnect_delay_seconds)
                    continue

            try:
                logger.info("Connecting to Central Brain WebSocket at %s", self.config.brain_ws_url)
                # Token in a header, never in the URL (URLs end up in access logs).
                async with websockets.connect(
                    self.config.brain_ws_url,
                    additional_headers={"Authorization": f"Bearer {self.auth_token}"},
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    logger.info("Connected to Central Brain WebSocket.")
                    await self._attach(ws)
                    heartbeat_task = asyncio.create_task(self._heartbeat_loop(ws))
                    receiver_task = asyncio.create_task(self._receiver_loop(ws))

                    done, pending = await asyncio.wait(
                        [heartbeat_task, receiver_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    self.ws = None

            except websockets.exceptions.InvalidStatus as e:
                # Hub refused the handshake (e.g. expired token): register again for a fresh one.
                logger.warning("Hub refused the agent socket (%s); re-registering.", e)
                self.auth_token = None
                await asyncio.sleep(self.config.reconnect_delay_seconds)
            except (websockets.exceptions.ConnectionClosed, ConnectionRefusedError, OSError) as e:
                logger.warning("WebSocket disconnected: %s. Reconnecting in %ss...", str(e), self.config.reconnect_delay_seconds)
                await asyncio.sleep(self.config.reconnect_delay_seconds)
            except Exception as e:
                logger.error("Unexpected error in agent loop: %s", str(e))
                await asyncio.sleep(self.config.reconnect_delay_seconds)
            finally:
                self.ws = None

    # --- Sending ------------------------------------------------------------

    async def _attach(self, ws: Any) -> None:
        """Flush messages buffered while offline (in order), then send live."""
        while self.outbox:
            raw = self.outbox[0]
            await ws.send(raw)  # raises on failure; the message stays queued
            self.outbox.popleft()
        self.ws = ws

    async def _send(self, message: Dict[str, Any]) -> None:
        """Send to the hub now, or queue it until the next connection (task output, results, stop acks)."""
        raw = json.dumps(message)
        ws = self.ws
        if ws is not None and not self.outbox:
            try:
                await ws.send(raw)
                return
            except Exception:
                self.ws = None
        self.outbox.append(raw)

    async def _heartbeat_loop(self, ws: Any):
        """Sends periodic hardware vitals telemetry."""
        while self.running:
            vitals = self.adapter.get_system_vitals()
            heartbeat_msg = {
                "type": "device.heartbeat",
                "device_id": self.config.device_id,
                "timestamp": asyncio.get_event_loop().time(),
                "metrics": {
                    "cpu_percent": vitals["cpu_percent"],
                    "ram_used_mb": vitals["ram_used_mb"],
                    "gpu_util_percent": None,
                    "disk_free_gb": vitals["disk_free_gb"],
                    # What is actually executing or waiting to execute here, by task ID.
                    "active_workloads": self.tracker.active_count,
                },
            }
            try:
                await ws.send(json.dumps(heartbeat_msg))
            except Exception:
                break
            await asyncio.sleep(self.config.heartbeat_interval_seconds)

    async def _receiver_loop(self, ws: Any):
        """Listens for commands and dispatches from Central Brain."""
        async for raw_msg in ws:
            try:
                data = json.loads(raw_msg)
                msg_type = data.get("type")

                if msg_type == "task.dispatch":
                    asyncio.create_task(self._execute_task(data))

                elif msg_type == "task.cancel":
                    asyncio.create_task(self._cancel_task(data))

                elif msg_type == "approval.resolved":
                    appr_id = data.get("approval_id")
                    approved = data.get("approved", False)
                    if appr_id in self.pending_approvals:
                        self.approval_results[appr_id] = approved
                        self.pending_approvals[appr_id].set()

                elif msg_type in ("approval.rejected", "error"):
                    appr_id = data.get("approval_id")
                    logger.warning("Hub rejected %s: [%s] %s", appr_id or data.get("task_id"), data.get("code"),
                                   data.get("reason") or data.get("message"))
                    if appr_id in self.pending_approvals:
                        self.approval_results[appr_id] = False
                        self.pending_approvals[appr_id].set()

            except Exception as e:
                logger.error("Error processing incoming message: %s", str(e))

    # --- Stop ---------------------------------------------------------------

    async def _cancel_task(self, data: Dict[str, Any]) -> None:
        task_id = data.get("task_id")
        if not task_id:
            return
        logger.info("Stop requested for task %s", task_id)
        outcome = await self.tracker.cancel(task_id)
        logger.info("Stop of %s: %s %s", task_id, outcome.get("outcome"), outcome.get("pids", ""))
        await self._send({"type": "task.cancel_ack", "task_id": task_id, "cancel_id": data.get("cancel_id"), **outcome})

    # --- Execution ----------------------------------------------------------

    async def _execute_task(self, data: Dict[str, Any]):
        task_id = data.get("task_id")
        tool_name = data.get("tool_name", "run_shell_command")
        args = data.get("arguments", {}) or {}

        tracked = self.tracker.start(task_id, interruptible=tool_name != "run_and_fix_project")
        if tracked is None:
            logger.warning("Ignoring repeated dispatch of task %s (already running or finished here).", task_id)
            return

        record: Dict[str, Any] = {"success": False, "result": None, "error": "Agent error"}
        try:
            record = await self._run_tracked(tracked, data, tool_name, args)
        except Exception as e:
            logger.exception("Task %s failed", task_id)
            record = {"success": False, "result": None, "error": str(e)}
        finally:
            self.tracker.finish(task_id, record)

        if record.get("cancelled"):
            return  # the stop acknowledgement reports this outcome
        await self._send({
            "type": "task.completed",
            "task_id": task_id,
            "success": record.get("success", False),
            "result": record.get("result"),
            "error": record.get("error"),
        })

    async def _run_tracked(
        self, tracked: TrackedTask, data: Dict[str, Any], tool_name: str, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        task_id = tracked.task_id
        logger.info("Executing task %s with tool '%s'", task_id, tool_name)
        await self._stream_output(task_id, "stdout", f"[Jarvis Agent] Starting task {task_id}...\n")

        # Safety evaluation
        risk, reason = self.safety.evaluate(tool_name, args, is_dangerous_flag=True)
        if risk == RiskLevel.BLOCKED:
            err = f"Action blocked by safety policy: {reason}"
            await self._stream_output(task_id, "stderr", f"❌ {err}\n")
            return {"success": False, "result": None, "error": err}

        if risk in (RiskLevel.CONFIRM, RiskLevel.CONFIRM_PIN):
            approved = await self._await_approval(tracked, data, tool_name, args, reason)
            if tracked.cancel_requested.is_set():
                return {"cancelled": True, "cancel_detail": "Stopped while waiting for approval; nothing was executed."}
            if not approved:
                err = "Action declined or timed out by user approval policy."
                await self._stream_output(task_id, "stderr", f"❌ {err}\n")
                return {"success": False, "result": None, "error": err}

        if tracked.cancel_requested.is_set():  # stop arrived right after the approval
            return {"cancelled": True, "cancel_detail": "Stopped before execution started; nothing was executed."}

        if tool_name == "run_and_fix_project":
            # Not interruptible: LLM calls, file edits and nested commands run in a worker thread.
            tracked.state = "running"
            project_path = args.get("project_path")
            command = args.get("command")
            await self._stream_output(task_id, "stdout", f"Running autonomous debugger on: {project_path}\n")
            fixer = AutonomousFixer(project_path=project_path)
            res = await asyncio.to_thread(fixer.fix_and_verify, command=command, max_iterations=3, verbose=False)
            return {"success": res.get("success", False), "result": res, "error": None}

        cmd = args.get("command", "")
        await self._stream_output(task_id, "stdout", f"Executing shell: {cmd}\n")
        timeout = float(data.get("timeout_seconds") or DEFAULT_TASK_TIMEOUT_SECONDS)

        async def forward(stream: str, text: str) -> None:
            await self._stream_output(task_id, stream, text)

        return await run_shell(tracked, cmd, forward, timeout=timeout, state=self.tracker.state)

    async def _await_approval(
        self, tracked: TrackedTask, data: Dict[str, Any], tool_name: str, args: Dict[str, Any], reason: str
    ) -> bool:
        """Ask the owner; returns approved. Ends early (False) if the task is stopped meanwhile."""
        task_id = tracked.task_id
        tracked.state = "awaiting_approval"
        appr_id = f"appr-{task_id[-6:]}"
        event = asyncio.Event()
        self.pending_approvals[appr_id] = event
        try:
            await self._send({
                "type": "approval.challenge",
                "approval_id": appr_id,
                "task_id": task_id,
                "action_type": data.get("action_type", "SHELL_COMMAND"),
                "tool_name": tool_name,
                "description": f"Execution of {tool_name} requires confirmation: {reason}",
                "payload": args,
            })
            await self._stream_output(task_id, "stdout", f"⚠️ Action requires approval: {reason}. Waiting for user confirmation...\n")
            waiters = {asyncio.ensure_future(event.wait()), asyncio.ensure_future(tracked.cancel_requested.wait())}
            try:
                await asyncio.wait(waiters, timeout=APPROVAL_TIMEOUT_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waiters:
                    w.cancel()
            if tracked.cancel_requested.is_set():
                return False
            return self.approval_results.get(appr_id, False)
        finally:
            # After this, a late approval.resolved for appr_id is ignored.
            self.pending_approvals.pop(appr_id, None)
            self.approval_results.pop(appr_id, None)

    async def _stream_output(self, task_id: str, stream: str, content: str):
        await self._send({
            "type": "task.output_stream",
            "task_id": task_id,
            "stream": stream,
            "content": content,
        })
