"""
Device agent daemon for the optional JARVIS hub.

Registers (with a signed proof of its device key), keeps an authenticated
WebSocket open with jittered exponential backoff, streams live task output,
and executes only an explicit allowlist of tools, each re-checked by the local
the policy gate and, when needed, the owner's approval through the hub.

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
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from agent.jarvis_agent.adapters.base_adapter import BaseOSAdapter
from agent.jarvis_agent.adapters.ubuntu_adapter import UbuntuComputeAdapter
from agent.jarvis_agent.adapters.wayland_adapter import WaylandEndeavourAdapter
from agent.jarvis_agent.core.config import AgentConfig, get_agent_config
from agent.jarvis_agent.core.executor import (  # noqa: F401 - re-exported for callers and tests
    DISPATCHABLE_TOOLS,
    MAX_CONCURRENT_TASKS,
    MAX_TASK_SECONDS,
    TaskExecutor,
    validate_dispatch,
)
from security.auto_approval import refuse_if_configured
from security.identity import DeviceIdentity, PublicIdentity, fingerprint
from shared.protocols import registration_message

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("JarvisAgent")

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
    def __init__(self, config: Optional[AgentConfig] = None, identity: Optional[DeviceIdentity] = None,
                 executor: Optional[TaskExecutor] = None, hub_keys: Optional[Path] = None):
        refuse_if_configured()
        self.config = config or get_agent_config()
        self.adapter: BaseOSAdapter = self._detect_adapter()
        key_dir = Path(os.getenv("JARVIS_KEY_DIR", Path.home() / ".config" / "jarvis" / "keys"))
        self.identity = identity or DeviceIdentity.load_or_create(key_dir, self.config.device_name)
        self.hub_keys = hub_keys or key_dir / "hubs.json"  # hub address -> its public identity, kept from first use
        self.auth_token: Optional[str] = None
        self.running = False
        # Shared with the peer mesh when run inside jarvis-node, so dedupe, approvals and e-stop are one state.
        self.executor = executor or TaskExecutor(work_dir=self.config.work_dir)

    # The executor owns task state; these keep the daemon's public surface stable.
    @property
    def running_tasks(self) -> Dict[str, asyncio.Task]:
        return self.executor.running_tasks

    @property
    def pending_approvals(self) -> Dict[str, asyncio.Future]:
        return self.executor.pending_approvals

    @property
    def emergency_stopped(self) -> bool:
        return self.executor.emergency_stopped

    @property
    def gate(self):
        return self.executor.gate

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
            body = resp.json()
            try:
                self.executor.hub = self._known_hub(body.get("hub"))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                logger.error("Not connecting to the hub: %s", exc)
                return False
            self.auth_token = body.get("auth_token")
            logger.info("Registered with hub as %s", self.config.device_id)
            return True
        logger.error("Registration rejected: %s - %s", resp.status_code, resp.text[:300])
        return False

    def _known_hub(self, offered: Any) -> PublicIdentity:
        """Trust on first use: later the hub at this address must show the same key, or its answers are worthless."""
        hub = PublicIdentity.from_dict(offered or {})
        known = json.loads(self.hub_keys.read_text()) if self.hub_keys.exists() else {}
        before = known.get(self.config.brain_url)
        if before is None:
            known[self.config.brain_url] = hub.to_dict()
            self.hub_keys.parent.mkdir(parents=True, exist_ok=True)
            self.hub_keys.write_text(json.dumps(known, indent=1))
            logger.info("First contact with this hub, remembering its key %s", fingerprint(hub.signing_key))
        elif before["signing_key"] != hub.signing_key:
            raise ValueError(f"its key has changed to {fingerprint(hub.signing_key)}. If you reinstalled the hub, "
                             f"remove its entry from {self.hub_keys}")
        return hub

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
        await self.executor.handle(ws, data)

    def emergency_stop(self) -> None:
        self.executor.emergency_stop()
