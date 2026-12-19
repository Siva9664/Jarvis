"""Find other JARVIS nodes on the local network with mDNS / DNS-SD (the `zeroconf` package).

Each node announces `_jarvis._tcp` with its device id, name and port. An announcement is only a hint where to dial:
it is not authenticated and grants nothing. The connection itself is mutual TLS, so a forged announcement leads to
a failed handshake.

mDNS does not cross Tailscale or other routed networks. There, devices are dialed at the Tailscale IP or MagicDNS
name stored when they were paired.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set

import psutil
from zeroconf import InterfaceChoice, ServiceStateChange
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

from mesh import protocol as P

logger = logging.getLogger("jarvis.mesh.discovery")

SERVICE_TYPE = "_jarvis._tcp.local."


@dataclass
class DiscoveredPeer:
    device_id: str
    name: str
    host: str
    port: int

    @property
    def address(self) -> str:
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"


def local_addresses() -> Set[str]:
    return {a.address for addrs in psutil.net_if_addrs().values() for a in addrs if a.family == socket.AF_INET}


class Discovery:
    def __init__(self, device_id: str, name: str, mesh_port: int, *, interfaces: Any = InterfaceChoice.All,
                 on_peer: Optional[Callable[[DiscoveredPeer], None]] = None, check_interval: float = 15.0):
        self.device_id = device_id
        self.name = name
        self.mesh_port = mesh_port
        self.interfaces = interfaces
        self.on_peer = on_peer
        self.check_interval = check_interval
        self.peers: Dict[str, DiscoveredPeer] = {}
        self._zc: Optional[AsyncZeroconf] = None
        self._browser: Optional[AsyncServiceBrowser] = None
        self._addresses: Set[str] = set()
        self._tasks: Set[asyncio.Task] = set()
        self._watch: Optional[asyncio.Task] = None

    async def start(self) -> None:
        await self._open()
        self._watch = asyncio.create_task(self._watch_network())

    async def stop(self) -> None:
        if self._watch is not None:
            self._watch.cancel()
            await asyncio.gather(self._watch, return_exceptions=True)
        await self._close()

    def _own_addresses(self) -> List[str]:
        if isinstance(self.interfaces, list):
            return list(self.interfaces)
        return sorted(a for a in local_addresses() if not a.startswith("127."))

    async def _open(self) -> None:
        self._addresses = local_addresses()
        self._zc = AsyncZeroconf(interfaces=self.interfaces)
        info = AsyncServiceInfo(SERVICE_TYPE, f"{self.device_id}.{SERVICE_TYPE}", port=self.mesh_port,
                                parsed_addresses=self._own_addresses(), server=f"{self.device_id}.local.",
                                properties={"id": self.device_id, "name": self.name[:60], "v": str(P.MESH_VERSION)})
        self._browser = AsyncServiceBrowser(self._zc.zeroconf, SERVICE_TYPE, handlers=[self._changed])
        await self._zc.async_register_service(info)

    async def _close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._browser is not None:
            await self._browser.async_cancel()
        if self._zc is not None:
            await self._zc.async_unregister_all_services()
            await self._zc.async_close()
        self._browser = self._zc = None

    async def _watch_network(self) -> None:
        """Announce again after joining another Wi-Fi or hotspot."""
        while True:
            await asyncio.sleep(self.check_interval)
            if local_addresses() != self._addresses:
                logger.info("Network changed; restarting discovery")
                try:
                    await self._close()
                    await self._open()
                except OSError as exc:  # no network right now: the next check tries again
                    self._addresses = set()
                    logger.info("Discovery unavailable: %s", exc)

    def _changed(self, zeroconf, service_type: str, name: str, state_change: ServiceStateChange) -> None:
        device_id = name.removesuffix(f".{SERVICE_TYPE}")
        if device_id == self.device_id:
            return
        if state_change is ServiceStateChange.Removed:
            self.peers.pop(device_id, None)
            return
        task = asyncio.ensure_future(self._resolve(zeroconf, name, device_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _resolve(self, zeroconf, name: str, device_id: str) -> None:
        info = AsyncServiceInfo(SERVICE_TYPE, name)
        if not await info.async_request(zeroconf, 3000) or not info.port:
            return
        addresses = info.parsed_scoped_addresses()
        if not addresses:
            return
        shown = (info.properties or {}).get(b"name") or b""
        peer = DiscoveredPeer(device_id, shown.decode(errors="replace")[:60] or device_id, addresses[0], info.port)
        if self.peers.get(device_id) != peer:
            self.peers[device_id] = peer
            if self.on_peer:
                self.on_peer(peer)
