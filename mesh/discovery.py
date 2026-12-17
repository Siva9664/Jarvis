"""Direct LAN / Wi-Fi discovery with signed UDP beacons.

Each node broadcasts a small self-signed beacon (`identity`, mesh port) every
few seconds and listens for others. A beacon proves only that its sender holds
the private key for the identity it names; it grants nothing. Trust still
comes from pairing, and every mesh link authenticates independently, so a
spoofed or replayed beacon can at most make us dial an address that then
fails authentication.

Broadcast does not cross Tailscale or routed networks: for those, peers are
dialed at the address stored in the trust store, and `extra_targets` lets a
node unicast beacons to known addresses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from mesh import protocol as P
from security.envelope import EnvelopeError, ReplayGuard, open_envelope, seal
from security.identity import DeviceIdentity, PublicIdentity

logger = logging.getLogger("jarvis.mesh.discovery")

BEACON = "beacon"
MAX_BEACON_BYTES = 2048


@dataclass
class DiscoveredPeer:
    identity: PublicIdentity
    host: str
    port: int
    last_seen: float

    @property
    def address(self) -> str:
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"


class Discovery(asyncio.DatagramProtocol):
    def __init__(
        self,
        identity: DeviceIdentity,
        mesh_port: int,
        *,
        listen_port: int = P.DEFAULT_DISCOVERY_PORT,
        broadcast_port: Optional[int] = None,
        interval: float = 5.0,
        broadcast: bool = True,
        extra_targets: Iterable[Tuple[str, int]] = (),
        on_peer: Optional[Callable[[DiscoveredPeer], None]] = None,
        expiry_seconds: float = 30.0,
    ):
        self.identity = identity
        self.mesh_port = mesh_port
        self.listen_port = listen_port
        self.broadcast_port = broadcast_port or listen_port
        self.interval = interval
        self.broadcast = broadcast
        self.extra_targets: List[Tuple[str, int]] = list(extra_targets)
        self.on_peer = on_peer
        self.expiry = expiry_seconds
        self.peers: Dict[str, DiscoveredPeer] = {}
        self.replay = ReplayGuard()
        self.transport: Optional[asyncio.DatagramTransport] = None
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(("0.0.0.0", self.listen_port))
        self.listen_port = sock.getsockname()[1]
        self.transport, _ = await loop.create_datagram_endpoint(lambda: self, sock=sock)
        self._task = asyncio.create_task(self._beacon_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self.transport:
            self.transport.close()

    def beacon(self) -> bytes:
        env = seal(self.identity, BEACON, {"identity": self.identity.public.to_dict(), "port": self.mesh_port,
                                           "mesh_version": P.MESH_VERSION}, encrypt=False)
        return json.dumps(env, separators=(",", ":")).encode()

    def announce(self) -> None:
        if self.transport is None:
            return
        data = self.beacon()
        targets = list(self.extra_targets)
        if self.broadcast:
            targets.append(("255.255.255.255", self.broadcast_port))
        for target in targets:
            try:
                self.transport.sendto(data, target)
            except OSError as exc:  # no route / network down: keep going
                logger.debug("Beacon to %s failed: %s", target, exc)

    async def _beacon_loop(self) -> None:
        while True:
            self.announce()
            self._expire()
            await asyncio.sleep(self.interval)

    def _expire(self) -> None:
        cutoff = time.time() - self.expiry
        for pid in [p for p, d in self.peers.items() if d.last_seen < cutoff]:
            self.peers.pop(pid, None)

    def datagram_received(self, data: bytes, addr) -> None:
        if len(data) > MAX_BEACON_BYTES:
            return
        try:
            env = json.loads(data)
            body = env.get("body") or {}
            ident = PublicIdentity.from_dict(body.get("identity") or {})
            if ident.device_id == self.identity.device_id or env.get("type") != BEACON:
                return
            open_envelope(env, ident, None, self.replay)
            port = int(body["port"])
            if not 0 < port < 65536:
                return
        except (ValueError, KeyError, TypeError, AttributeError, EnvelopeError):
            return  # not ours, malformed or forged: ignore silently
        peer = DiscoveredPeer(ident, addr[0], port, time.time())
        is_new = ident.device_id not in self.peers or self.peers[ident.device_id].address != peer.address
        self.peers[ident.device_id] = peer
        if is_new and self.on_peer:
            self.on_peer(peer)
