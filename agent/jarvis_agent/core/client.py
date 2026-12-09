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
from typing import Any, Dict, Optional

import httpx
import websockets

from agent.jarvis_agent.adapters.base_adapter import BaseOSAdapter
from agent.jarvis_agent.adapters.ubuntu_adapter import UbuntuComputeAdapter
from agent.jarvis_agent.adapters.wayland_adapter import WaylandEndeavourAdapter
from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.core.config import AgentConfig, get_agent_config
from agent.jarvis_agent.tools.system_tools import run_shell_command
from shared.safety import RiskLevel, SafetyManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("JarvisAgent")

class DeviceAgentDaemon:
    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or get_agent_config()
        self.adapter: BaseOSAdapter = self._detect_adapter()
        self.auth_token: Optional[str] = None
        self.running = False
        self.pending_approvals: Dict[str, asyncio.Event] = {}
        self.approval_results: Dict[str, bool] = {}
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
                    heartbeat_task = asyncio.create_task(self._heartbeat_loop(ws))
                    receiver_task = asyncio.create_task(self._receiver_loop(ws))

                    done, pending = await asyncio.wait(
                        [heartbeat_task, receiver_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()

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

    async def _heartbeat_loop(self, ws: websockets.WebSocketClientProtocol):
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
                    "active_workloads": len(self.pending_approvals),
                },
            }
            try:
                await ws.send(json.dumps(heartbeat_msg))
            except Exception:
                break
            await asyncio.sleep(self.config.heartbeat_interval_seconds)

    async def _receiver_loop(self, ws: websockets.WebSocketClientProtocol):
        """Listens for commands and dispatches from Central Brain."""
        async for raw_msg in ws:
            try:
                data = json.loads(raw_msg)
                msg_type = data.get("type")

                if msg_type == "task.dispatch":
                    asyncio.create_task(self._execute_task(ws, data))

                elif msg_type == "approval.resolved":
                    appr_id = data.get("approval_id")
                    approved = data.get("approved", False)
                    if appr_id in self.pending_approvals:
                        self.approval_results[appr_id] = approved
                        self.pending_approvals[appr_id].set()

                elif msg_type == "error":
                    logger.warning(
                        "Hub rejected %s: [%s] %s",
                        data.get("approval_id") or data.get("task_id"),
                        data.get("code"),
                        data.get("message"),
                    )

            except Exception as e:
                logger.error("Error processing incoming message: %s", str(e))

    async def _execute_task(self, ws: websockets.WebSocketClientProtocol, data: Dict[str, Any]):
        task_id = data.get("task_id")
        tool_name = data.get("tool_name", "run_shell_command")
        args = data.get("arguments", {})

        logger.info("Executing task %s with tool '%s'", task_id, tool_name)
        await self._stream_output(ws, task_id, "stdout", f"[Jarvis Agent] Starting task {task_id}...\n")

        # Safety evaluation
        risk, reason = self.safety.evaluate(tool_name, args, is_dangerous_flag=True)
        if risk == RiskLevel.BLOCKED:
            err = f"Action blocked by safety policy: {reason}"
            await self._stream_output(ws, task_id, "stderr", f"❌ {err}\n")
            await ws.send(json.dumps({
                "type": "task.completed",
                "task_id": task_id,
                "success": False,
                "error": err,
            }))
            return

        if risk in (RiskLevel.CONFIRM, RiskLevel.CONFIRM_PIN):
            # Issue approval challenge to UI
            appr_id = f"appr-{task_id[-6:]}"
            event = asyncio.Event()
            self.pending_approvals[appr_id] = event

            await ws.send(json.dumps({
                "type": "approval.challenge",
                "approval_id": appr_id,
                "task_id": task_id,
                "action_type": data.get("action_type", "SHELL_COMMAND"),
                "tool_name": tool_name,
                "description": f"Execution of {tool_name} requires confirmation: {reason}",
                "payload": args,
            }))
            await self._stream_output(ws, task_id, "stdout", f"⚠️ Action requires approval: {reason}. Waiting for user confirmation...\n")

            # Wait up to 300 seconds for approval resolution
            try:
                await asyncio.wait_for(event.wait(), timeout=300)
                approved = self.approval_results.get(appr_id, False)
            except asyncio.TimeoutError:
                approved = False
            finally:
                self.pending_approvals.pop(appr_id, None)
                self.approval_results.pop(appr_id, None)

            if not approved:
                err = "Action declined or timed out by user approval policy."
                await self._stream_output(ws, task_id, "stderr", f"❌ {err}\n")
                await ws.send(json.dumps({
                    "type": "task.completed",
                    "task_id": task_id,
                    "success": False,
                    "error": err,
                }))
                return

        # Execute
        try:
            if tool_name == "run_and_fix_project":
                project_path = args.get("project_path")
                command = args.get("command")
                fixer = AutonomousFixer(project_path=project_path)
                await self._stream_output(ws, task_id, "stdout", f"Running autonomous debugger on: {project_path}\n")
                res = fixer.fix_and_verify(command=command, max_iterations=3, verbose=False)
                await ws.send(json.dumps({
                    "type": "task.completed",
                    "task_id": task_id,
                    "success": res.get("success", False),
                    "result": res,
                }))
            else:
                cmd = args.get("command", "")
                await self._stream_output(ws, task_id, "stdout", f"Executing shell: {cmd}\n")
                res = run_shell_command(cmd)
                if res.get("stdout"):
                    await self._stream_output(ws, task_id, "stdout", res["stdout"] + "\n")
                if res.get("stderr"):
                    await self._stream_output(ws, task_id, "stderr", res["stderr"] + "\n")

                await ws.send(json.dumps({
                    "type": "task.completed",
                    "task_id": task_id,
                    "success": res.get("success", False),
                    "result": res,
                }))
        except Exception as e:
            await ws.send(json.dumps({
                "type": "task.completed",
                "task_id": task_id,
                "success": False,
                "error": str(e),
            }))

    async def _stream_output(self, ws: websockets.WebSocketClientProtocol, task_id: str, stream: str, content: str):
        try:
            await ws.send(json.dumps({
                "type": "task.output_stream",
                "task_id": task_id,
                "stream": stream,
                "content": content,
            }))
        except Exception:
            pass
