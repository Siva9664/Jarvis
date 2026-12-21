"""A JARVIS peer node: listens, dials, pairs, delegates — no hub required.

Security model
--------------
* Links are WebSockets over mutual TLS 1.3. Each side accepts only certificates
  of paired devices, so an unpaired device fails the handshake, over LAN, Wi-Fi
  and Tailscale alike.
* A connection without a client certificate can do one thing: pair.
* The sender of a frame is the device that owns the link's certificate. It is
  looked up in the trust store for every frame, so a revoked peer is cut off
  mid-session.
* Requests need scopes (`mesh.protocol.REQUIRED_SCOPES`). Work starts only from
  a signed `TaskRequest`, which then passes the executor's allowlist, the policy
  gate and a signed owner approval. Chat never starts work.

Resilience
----------
* Outbound links to trusted peers redial forever with jittered backoff.
* Submitted tasks for an unreachable device wait on disk until they expire
  (`mesh.queue`). The owner's decisions (approval answers, cancellations, emergency stops) wait on disk until the
  device confirms them (`mesh.control`). Other small messages wait in a bounded outbox in memory.
* Unfinished tasks are sent again on reconnect and
  the remote executor's dedupe either ignores them (still running) or replays
  the stored completion (finished), so nothing runs twice.
* Emergency-stop state is last-writer-wins by timestamp, gossiped to every
  connected peer and exchanged in every hello, so a node that was offline
  learns about a stop the moment it reconnects.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import ssl
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Set

from pydantic import ValidationError
from websockets.asyncio.client import connect as ws_connect
from websockets.asyncio.server import serve as ws_serve
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from mesh import protocol as P
from mesh.control import CONTROL_SECONDS, MAX_ID, ControlLog
from mesh.queue import TaskQueue
from mesh.selection import Need, Offer, rank
from security.approvals import sign_approval
from security.identity import DeviceIdentity, PublicIdentity, fingerprint, verify_signature
from security.pairing import PairingError, PairingManager, short_auth_string
from security.policy import action_hash, default_engine
from security.scopes import Scope, scope_for_operation
from security.tls import (
    TLSIdentityError,
    client_context,
    device_of,
    pairing_context,
    peer_certificate,
    server_context,
    signing_key_of,
)
from security.trust import TrustedPeer, TrustStore
from shared.protocols import (
    MAX_TASK_LIFETIME_SECONDS,
    ApprovalRequest,
    ApprovalResponse,
    CapabilityAdvert,
    TaskRequest,
    TaskResult,
    TaskState,
    TaskStep,
    TaskUpdate,
)

logger = logging.getLogger("jarvis.mesh")

ChatHandler = Callable[[str, str], str]  # (peer_id, message) -> reply
# (executor device, request) -> approve?, or (approve?, PIN), or None for no answer
ApprovalHandler = Callable[[str, Dict[str, Any]], Awaitable[Any]]


class MeshError(RuntimeError):
    pass


class PeerUnavailable(MeshError):
    pass


class FrameError(MeshError):
    """A frame that must not be processed."""


CLOCK_SKEW_SECONDS = 120
MAX_WAITING_PER_PEER = 32
# Wait for the owner, a model, a PIN check or a database; handled beside the message loop.
_SLOW = {P.APPROVAL_CHALLENGE, P.CHAT, P.APPROVAL_RESOLVED, P.MEMORY_PULL, P.MEMORY_PUSH}
MAX_GENERATE_CHARS = 60_000
MAX_ANSWER_TOKENS = 8192
# Answer length of a thinking model, and of a quick first try; whether to free the model's memory afterwards.
GENERATE_LIMITS = ("thinking_tokens", "quick_tokens", "release")
QUEUE_SECONDS = 6 * 3600  # how long a submitted task waits for an offline device unless told otherwise


@dataclass
class Link:
    peer_id: str
    ws: Any
    outbound: bool
    opened_at: float = field(default_factory=time.time)


@dataclass
class DelegatedTask:
    request: TaskRequest
    future: asyncio.Future
    on_output: Optional[Callable[[str, str], None]] = None
    sent: bool = False
    queued: bool = False  # also kept on disk (`submit`)

    @property
    def peer_id(self) -> str:
        return self.request.target_device

    @property
    def expired(self) -> bool:
        return self.request.expires_at < time.time()


def _failed(task_id: str, error: str) -> Dict[str, Any]:
    return {"task_id": task_id, "success": False, "result": {}, "error": error}


class _PeerChannel:
    """Executor channel: turns executor messages into the mesh schemas and maps task ids back."""

    def __init__(self, node: "PeerNode", peer_id: str):
        self.node = node
        self.peer_id = peer_id
        self.prefix = f"{peer_id}/"
        peer = node.trust.get(peer_id)
        # Only a device the owner approves from speaks for the owner; what other peers ask is untrusted.
        self.owner_device = peer is not None and peer.has_scope(Scope.APPROVE)

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        if isinstance(msg.get("task_id"), str) and msg["task_id"].startswith(self.prefix):
            msg["task_id"] = msg["task_id"][len(self.prefix):]
        kind = msg.pop("type")
        if kind == "task.output_stream":
            msg_type, body = P.TASK_UPDATE, TaskUpdate(**msg).model_dump()
        elif kind == "task.completed":
            msg_type, body = P.TASK_RESULT, TaskResult(**msg, device_id=self.node.device_id).model_dump()
        elif kind == P.APPROVAL_CHALLENGE:
            msg_type, body = kind, msg
            await self.node._broadcast_challenge(self.peer_id, msg)
        else:
            raise ValueError(f"unexpected executor message {kind}")
        await self.node.send(self.peer_id, msg_type, body, queue_if_offline=True)


class _LocalChannel:
    """Executor channel for a task this device gives itself: the same allowlist, policy gate and approvals."""

    owner_device = True

    def __init__(self, node: "PeerNode", on_output: Optional[Callable[[str, str], None]]):
        self.node = node
        self.peer_id = node.device_id
        self.prefix = f"{node.device_id}/"
        self.on_output = on_output
        self.result: asyncio.Future = asyncio.get_running_loop().create_future()

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        msg["task_id"] = str(msg.get("task_id")).removeprefix(self.prefix)
        kind = msg.pop("type")
        if kind == "task.output_stream" and self.on_output:
            self.on_output(msg["stream"], msg["content"])
        elif kind == "task.completed" and not self.result.done():
            self.result.set_result(dict(msg, device_id=self.node.device_id))
        elif kind == P.APPROVAL_CHALLENGE:  # also on the owner's other devices; this screen already shows it
            await self.node._broadcast_challenge(self.peer_id, msg)


class PeerNode:
    def __init__(
        self,
        identity: DeviceIdentity,
        trust: TrustStore,
        *,
        host: str = "0.0.0.0",
        port: int = P.DEFAULT_MESH_PORT,
        executor=None,
        chat_handler: Optional[ChatHandler] = None,
        generate_handler: Optional[Callable[..., str]] = None,
        on_advert: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        capabilities: Any = None,
        on_estop: Optional[Callable[[Dict[str, Any]], None]] = None,
        memory_export: Optional[Callable[[str, Any], Dict[str, Any]]] = None,
        memory_apply: Optional[Callable[[str, List[Dict[str, Any]]], Dict[str, int]]] = None,
        live_status: Optional[Callable[[], Dict[str, Any]]] = None,
        estop_path: Optional[Path] = None,
        queue_path: Optional[Path] = None,
        advert_interval: float = 60.0,
    ):
        self.identity = identity
        self.trust = trust
        self.host = host
        self.port = port
        self.executor = executor
        self.chat_handler = chat_handler
        self.generate_handler = generate_handler  # (peer_id, messages, model, think) -> text; no memory, no tools
        self.on_advert = on_advert
        self.capabilities = capabilities or {}  # CapabilityAdvert fields, or a function that returns them
        self.advert_interval = advert_interval
        self.queue = TaskQueue(queue_path)
        self.control = ControlLog(Path(queue_path).with_name("control.db") if queue_path else None)
        self.on_estop = on_estop
        self.on_connected: Optional[Callable[[str], None]] = None  # (peer_id), after every new connection
        self.memory_export = memory_export  # (peer_id, have) -> {events, more, have}; shared only
        self.memory_apply = memory_apply  # (peer_id, events) -> merge stats (events are screened there)
        self.pairing = PairingManager(identity, trust)
        self.links: Dict[str, List[Link]] = {}
        self.outbox: Dict[str, Deque[tuple]] = {}
        self.remote_capabilities: Dict[str, Dict[str, Any]] = {}
        self.delegated: Dict[str, DelegatedTask] = {}
        self.pending: Dict[str, asyncio.Future] = {}
        self._syncing: Dict[str, set] = {}  # peer -> memory requests waiting for its answer
        self.apps: Dict[str, str] = {}  # task id -> device, for projects we started that keep running
        self.approval_handler: Optional[ApprovalHandler] = None
        self.estop_state: Dict[str, Any] = {"active": False, "id": None, "ts": 0.0, "by": None}
        self._seen_estops: Set[str] = set()
        self.live_status = live_status
        self.estop_path = Path(estop_path) if estop_path else None
        self._load_estop()
        self._dialers: Dict[str, asyncio.Task] = {}
        self._background: Dict[int, tuple] = {}  # (peer, task id or "") and the asyncio task
        self._turns: Dict[str, asyncio.Lock] = {}
        self._deciding: Set[tuple] = set()  # (peer, control id) being carried out; a second copy has to wait for it
        self._server = None
        self._connected_events: Dict[str, asyncio.Event] = {}
        self._last_advert = time.monotonic()
        self.running = False
        self._tls: Optional[ssl.SSLContext] = None
        self._housekeeper: Optional[asyncio.Task] = None

    # --- lifecycle ------------------------------------------------------------
    @property
    def device_id(self) -> str:
        return self.identity.device_id

    def _load_estop(self) -> None:
        """A stop outlives a restart of this device, even when no other device is reachable to repeat it."""
        if self.estop_path is None or not self.estop_path.exists():
            return
        try:
            state = json.loads(self.estop_path.read_text())
            self.estop_state = {"active": bool(state["active"]), "id": str(state["id"]), "ts": float(state["ts"]),
                                "by": state.get("by")}
        except (OSError, ValueError, KeyError, TypeError):
            logger.error("Unreadable emergency-stop state; staying stopped until the owner resumes")
            self.estop_state = {"active": True, "id": "unreadable", "ts": 0.0, "by": self.device_id}
        if self.estop_state["active"] and self.executor is not None:
            self.executor.emergency_stop()

    def _save_estop(self) -> None:
        if self.estop_path is not None:
            tmp = self.estop_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.estop_state))
            os.replace(tmp, self.estop_path)

    async def start(self) -> None:
        self.running = True
        loop = asyncio.get_running_loop()
        for request, sent in self.queue.unfinished():  # submitted before this device restarted
            self.delegated[request.task_id] = DelegatedTask(request, loop.create_future(), sent=sent, queued=True)
        self._tls = server_context(self.identity, [p.certificate for p in self.trust.list() if p.certificate])
        self._server = await ws_serve(self._serve_conn, self.host, self.port, ssl=self._tls,
                                      max_size=P.MAX_FRAME_BYTES,
                                      ping_interval=20, ping_timeout=20)
        self.port = self._server.sockets[0].getsockname()[1]
        self._housekeeper = asyncio.create_task(self._housekeeping())
        logger.info("Mesh node %s listening on %s:%s", self.device_id, self.host, self.port)

    async def stop(self) -> None:
        self.running = False
        if self._housekeeper is not None:
            self._housekeeper.cancel()
        working = [t for _, t in self._background.values()]
        for task in [*self._dialers.values(), *working]:
            task.cancel()
        await asyncio.gather(*self._dialers.values(), *working, return_exceptions=True)
        self._dialers.clear()
        for links in list(self.links.values()):
            for link in list(links):
                await link.ws.close()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        for fut in list(self.pending.values()) + [d.future for d in self.delegated.values() if not d.queued]:
            if not fut.done():
                fut.set_exception(PeerUnavailable("node stopped"))

    async def _housekeeping(self) -> None:
        """Send capability adverts and give up on tasks nobody could deliver in time."""
        while True:
            await asyncio.sleep(min(self.advert_interval, 15.0))
            try:
                self._expire_tasks()
                self.control.tidy()
                if time.monotonic() - self._last_advert >= self.advert_interval:
                    await self.advertise()
            except Exception:  # noqa: BLE001 - must keep running
                logger.exception("Mesh housekeeping failed")

    def _expire_tasks(self) -> None:
        for task in list(self.delegated.values()):
            if task.queued and task.expired and not task.sent:
                self._finish(task, _failed(task.request.task_id,
                                           "expired: the device did not come online in time; nothing was run"))

    def advert(self) -> Dict[str, Any]:
        fields = self.capabilities() if callable(self.capabilities) else self.capabilities
        state = "stopped" if self.estop_state.get("active") else "online"
        return CapabilityAdvert(**{"name": self.identity.name, **fields, "device_id": self.device_id,
                                   "online_status": state, "sent_at": time.time()}).model_dump()

    async def advertise(self) -> None:
        self._last_advert = time.monotonic()
        advert = await asyncio.to_thread(self.advert)
        for pid in self.connected_peers():
            peer = self.trust.get(pid)
            if peer is not None and peer.has_scope(Scope.STATUS):
                await self._send_quiet(pid, P.CAPABILITIES, advert)

    def _store_advert(self, peer_id: str, body: Any) -> None:
        try:
            advert = CapabilityAdvert(**{**body, "device_id": peer_id})  # a device can only speak for itself
        except (TypeError, ValidationError) as exc:
            logger.warning("Ignoring malformed capabilities from %s: %s", peer_id, exc)
            return
        self.remote_capabilities[peer_id] = advert.model_dump()
        if self.on_advert is not None:
            self.on_advert(peer_id, self.remote_capabilities[peer_id])

    def is_connected(self, peer_id: str) -> bool:
        return bool(self.links.get(peer_id))

    def connected_peers(self) -> List[str]:
        return [pid for pid, links in self.links.items() if links]

    async def wait_connected(self, peer_id: str, timeout: float = 10.0) -> None:
        if self.is_connected(peer_id):
            return
        event = self._connected_events.setdefault(peer_id, asyncio.Event())
        await asyncio.wait_for(event.wait(), timeout)

    # --- framing --------------------------------------------------------------
    @staticmethod
    def _frame(msg_type: str, body: Dict[str, Any]) -> str:
        return json.dumps({"t": msg_type, "b": body})

    def _open(self, raw: Any, peer_id: str) -> tuple[TrustedPeer, str, Dict[str, Any]]:
        """A frame from the device that owns the link's certificate, if it is still trusted."""
        peer = self.trust.get(peer_id)
        if peer is None:
            raise FrameError("sender is not trusted (unknown or revoked)")
        try:
            frame = json.loads(raw)
            msg_type, body = frame["t"], frame["b"]
        except (TypeError, ValueError, KeyError) as exc:
            raise FrameError("malformed frame") from exc
        if not isinstance(msg_type, str) or not isinstance(body, dict):
            raise FrameError("malformed frame")
        return peer, msg_type, body

    async def send(self, peer_id: str, msg_type: str, body: Dict[str, Any], queue_if_offline: bool = False) -> bool:
        """Send to a trusted peer over any live link. Returns False if queued or dropped."""
        if self.trust.get(peer_id) is None:
            raise MeshError(f"{peer_id} is not a trusted peer")
        frame = self._frame(msg_type, body)
        for link in reversed(self.links.get(peer_id, [])):
            try:
                await link.ws.send(frame)
                return True
            except ConnectionClosed:
                continue
        if queue_if_offline:
            box = self.outbox.setdefault(peer_id, deque(maxlen=P.OUTBOX_LIMIT))
            box.append((msg_type, body))
            return False
        raise PeerUnavailable(f"{peer_id} is not connected")

    # --- inbound connections --------------------------------------------------
    async def _serve_conn(self, ws) -> None:
        address = ws.remote_address[0] if ws.remote_address else None
        certificate = peer_certificate(ws)
        if certificate is None:  # not a paired device: pairing is all it can do
            await self._handle_pairing(ws, address)
            return
        try:
            peer_id = device_of(certificate)
            peer, msg_type, body = self._open(await asyncio.wait_for(ws.recv(), timeout=15), peer_id)
        except (asyncio.TimeoutError, ConnectionClosed):
            return
        except (FrameError, TLSIdentityError) as exc:  # e.g. revoked since this listener started
            logger.warning("Rejected connection from %s: %s", address, exc)
            await ws.close(1008, "not paired")
            return
        if msg_type != P.HELLO or body.get("mesh_version") != P.MESH_VERSION or not P.allowed(peer.has_scope, P.HELLO):
            await ws.close(1008, "hello with a supported version required")
            return
        link = Link(peer_id, ws, outbound=False)
        await self.send_hello(peer_id, ws)
        await self._on_hello(peer, body, address)
        await self._run_link(link)

    async def _handle_pairing(self, ws, address: Optional[str]) -> None:
        async def receive(expected: str) -> Dict[str, Any]:
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
            if not isinstance(message, dict) or message.get("type") != expected:
                raise PairingError(f"expected {expected}")
            return message

        try:
            session, reply = self.pairing.respond(await receive(P.PAIR_START))
            await ws.send(json.dumps({"type": P.PAIR_REPLY, **reply}))
            peer, proof = self.pairing.accept(session, await receive(P.PAIR_CONFIRM))
        except (asyncio.TimeoutError, ConnectionClosed):
            return
        except (PairingError, ValueError, TypeError) as exc:
            logger.warning("Pairing request from %s refused: %s", address, exc)
            await ws.send(json.dumps({"type": P.PAIR_REJECT, "reason": "pairing refused"}))
            await ws.close()
            return
        self._accept_certificate(peer)
        logger.warning("Paired with %s (%s) scopes=%s SAS=%s", peer.identity.name, peer.device_id,
                       sorted(s.value for s in peer.scopes), short_auth_string(self.identity.public, peer.identity))
        await ws.send(json.dumps({"type": P.PAIR_ACCEPT, **proof}))
        await ws.close()

    def _accept_certificate(self, peer: TrustedPeer) -> None:
        if self._tls is not None and peer.certificate:
            self._tls.load_verify_locations(cadata=peer.certificate)

    # --- outbound connections -------------------------------------------------
    def dial(self, peer_id: str, address: Optional[str] = None) -> None:
        """Keep a link to a trusted peer open forever (until stop/forget)."""
        if address:
            self.trust.touch(peer_id, address=address)
        task = self._dialers.get(peer_id)
        if task is None or task.done():
            self._dialers[peer_id] = asyncio.create_task(self._dial_loop(peer_id))

    def forget(self, peer_id: str) -> None:
        task = self._dialers.pop(peer_id, None)
        if task:
            task.cancel()

    async def disconnect(self, peer_id: str, reason: str = "revoked") -> None:
        """Stop dialing a peer and close every open link to it now (used on revoke)."""
        self.forget(peer_id)
        self.control.withdraw(f"the device was {reason}", peer=peer_id)
        for link in list(self.links.get(peer_id, [])):
            await link.ws.close(1008, reason)
        for task in list(self.delegated.values()):
            if task.peer_id == peer_id and not task.future.done():
                task.future.set_exception(PeerUnavailable(f"{peer_id} was {reason}"))

    async def _dial_loop(self, peer_id: str) -> None:
        attempt = 0
        while self.running:
            peer = self.trust.get(peer_id)
            if peer is None:
                logger.warning("Stopped dialing %s: no longer trusted", peer_id)
                return
            target = P.parse_address(peer.address or "")
            if target is None:
                await asyncio.sleep(P.backoff_delay(attempt, cap=30))
                attempt += 1
                continue
            if not peer.certificate:
                logger.warning("Cannot connect to %s: it was paired before links used TLS; pair it again", peer_id)
                return
            try:
                async with ws_connect(P.ws_url(*target), ssl=client_context(self.identity, peer.certificate),
                                      max_size=P.MAX_FRAME_BYTES, open_timeout=10,
                                      ping_interval=20, ping_timeout=20) as ws:
                    if device_of(peer_certificate(ws) or b"") != peer_id:
                        raise FrameError("a different device answered")
                    await self.send_hello(peer_id, ws)
                    peer, msg_type, body = self._open(await asyncio.wait_for(ws.recv(), timeout=15), peer_id)
                    if msg_type != P.HELLO or body.get("mesh_version") != P.MESH_VERSION:
                        raise FrameError("expected hello with a supported version")
                    attempt = 0
                    await self._on_hello(peer, body, None)
                    await self._run_link(Link(peer_id, ws, outbound=True))
            except asyncio.CancelledError:
                raise
            except (OSError, asyncio.TimeoutError, ConnectionClosed, InvalidHandshake, FrameError,
                    TLSIdentityError) as exc:
                logger.info("Link to %s failed: %s", peer_id, exc)
            except Exception:  # noqa: BLE001 - keep redialing whatever happens
                logger.exception("Unexpected error on link to %s", peer_id)
            if self.running:
                await asyncio.sleep(P.backoff_delay(attempt, base=0.5, cap=30))
                attempt += 1

    # --- session --------------------------------------------------------------
    async def send_hello(self, peer_id: str, ws) -> None:
        peer = self.trust.get(peer_id)
        if peer is None:
            raise MeshError("not trusted")
        advert = await asyncio.to_thread(self.advert) if peer.has_scope(Scope.STATUS) else {"name": self.identity.name}
        await ws.send(self._frame(P.HELLO, {
            "capabilities": advert,
            "estop": self.estop_state,
            "mesh_version": P.MESH_VERSION,
        }))

    async def _on_hello(self, peer: TrustedPeer, body: Dict[str, Any], address: Optional[str]) -> None:
        self._store_advert(peer.device_id, body.get("capabilities"))
        self.trust.touch(peer.device_id)
        estop = body.get("estop")
        if isinstance(estop, dict) and peer.has_scope(Scope.APPROVE):
            await self._apply_estop(estop, from_peer=peer.device_id)
        if self.on_connected is not None:
            self.on_connected(peer.device_id)

    async def _run_link(self, link: Link) -> None:
        links = self.links.setdefault(link.peer_id, [])
        links.append(link)
        event = self._connected_events.setdefault(link.peer_id, asyncio.Event())
        event.set()
        logger.info("Link up: %s (%s)", link.peer_id, "out" if link.outbound else "in")
        try:
            await self._flush(link.peer_id)
            async for raw in link.ws:
                try:
                    peer, msg_type, body = self._open(raw, link.peer_id)
                except FrameError as exc:
                    logger.warning("Dropping frame on link %s: %s", link.peer_id, exc)
                    if self.trust.get(link.peer_id) is None:
                        await link.ws.close(1008, "revoked")
                        return
                    continue
                if not P.allowed(peer.has_scope, msg_type):
                    # A refused approval answer says nothing about the task itself, so the task is not named.
                    about = None if msg_type == P.APPROVAL_RESOLVED else body.get("task_id")
                    await self.send(peer.device_id, P.ERROR, {"code": "forbidden", "request": msg_type,
                                                              "task_id": about, "rid": body.get("rid"),
                                                              "control_id": body.get("control_id"),
                                                              "message": f"missing scope for {msg_type}"})
                    continue
                if msg_type in _SLOW:  # an emergency stop must get through while the owner decides or a model writes
                    self._in_background(peer, msg_type, body)
                else:
                    await self._dispatch_safely(peer, msg_type, body)
        except ConnectionClosed:
            pass
        finally:
            links.remove(link)
            # The question or its answer may have been lost with this link. Asking again is harmless; waiting is not.
            for fut in self._syncing.pop(link.peer_id, ()):
                if not fut.done():
                    fut.set_exception(PeerUnavailable("the connection was lost during the memory sync"))
            if not links:
                self._connected_events.pop(link.peer_id, None)
                if link.peer_id in self.remote_capabilities:
                    self.remote_capabilities[link.peer_id]["online_status"] = "offline"
            logger.info("Link down: %s", link.peer_id)

    async def _dispatch_safely(self, peer: TrustedPeer, msg_type: str, body: Dict[str, Any]) -> None:
        try:
            await self._dispatch(peer, msg_type, body)
        except Exception:  # noqa: BLE001 - one bad message must not kill the link
            logger.exception("Error handling %s from %s", msg_type, peer.device_id)

    def _in_background(self, peer: TrustedPeer, msg_type: str, body: Dict[str, Any]) -> None:
        """Approvals run side by side. Other slow requests of one peer wait for each other, as before."""
        asking = msg_type == P.APPROVAL_CHALLENGE
        key = (peer.device_id, str(body.get("task_id")) if asking else "")
        if len([1 for k, _ in self._background.values() if k[0] == peer.device_id]) >= MAX_WAITING_PER_PEER:
            logger.warning("Too many open requests from %s; dropping %s", peer.device_id, msg_type)
            return

        async def work() -> None:
            if asking:
                return await self._dispatch_safely(peer, msg_type, body)
            async with self._turns.setdefault(peer.device_id, asyncio.Lock()):
                await self._dispatch_safely(peer, msg_type, body)

        task = asyncio.create_task(work())
        self._background[id(task)] = (key, task)
        task.add_done_callback(lambda t: self._background.pop(id(t), None))

    def _withdraw_prompts(self, peer_id: str, task_id: str) -> None:
        """The task is over: nobody needs to approve anything for it any more."""
        for key, task in list(self._background.values()):
            if key == (peer_id, task_id):
                task.cancel()

    async def send_control(self, peer_id: str, msg_type: str, body: Dict[str, Any], *, about: str,
                           expires_at: Optional[float] = None) -> bool:
        """Send one of the owner's decisions, now or when the device is back. True if it was sent now; whether the
        device did it is known when it confirms (`control.entries`)."""
        if self.trust.get(peer_id) is None:
            raise MeshError(f"{peer_id} is not a trusted peer")
        control_id = self.control.add(peer_id, msg_type, body, about, expires_at or time.time() + CONTROL_SECONDS)
        return await self._send_decision(peer_id, control_id, msg_type, body)

    async def _send_decision(self, peer_id: str, control_id: str, msg_type: str, body: Dict[str, Any]) -> bool:
        try:
            await self.send(peer_id, msg_type, {**body, "control_id": control_id})
        except MeshError:
            return False
        self.control.mark_sent(control_id)
        return True

    async def _handle_decision(self, peer: TrustedPeer, msg_type: str, body: Dict[str, Any]) -> None:
        """Do it once, and say what came of it. Asked again, give the same answer."""
        control_id = body.pop("control_id", None)
        known = isinstance(control_id, str) and 0 < len(control_id) <= MAX_ID
        answer = self.control.handled(peer.device_id, control_id) if known else None
        if answer is None:
            if known and (peer.device_id, control_id) in self._deciding:
                return  # the same message came over a second link; the first one answers
            self._deciding.add((peer.device_id, control_id))
            about = str(body.get("id" if msg_type == P.ESTOP else "task_id") or "")
            try:
                if msg_type == P.TASK_CANCEL:
                    answer = self._cancel_for(peer.device_id, about)
                elif msg_type == P.ESTOP:
                    answer = await self._estop_from(peer.device_id, body)
                else:
                    answer = await self._handle_approval_answer(peer, body)
                if known:
                    self.control.remember(peer.device_id, control_id, msg_type, about, answer)
            finally:
                self._deciding.discard((peer.device_id, control_id))
        if known:
            try:
                await self.send(peer.device_id, P.CONTROL_ACK, {"control_id": control_id, **answer})
            except MeshError:
                pass  # it will ask again

    def _cancel_for(self, peer_id: str, task_id: str) -> Dict[str, Any]:
        if self.executor is None:
            return {"ok": False, "detail": "this device does not run tasks"}
        full_id = f"{peer_id}/{task_id}"
        if self.executor.state_of(full_id)["state"] == "completed" and full_id not in self.executor.apps:
            return {"ok": True, "state": "completed", "detail": "It had already finished."}
        if self.executor.cancel(full_id):
            return {"ok": True, "state": "cancelled", "detail": "Stopped."}
        return {"ok": True, "state": "unknown", "detail": "It was not running."}

    async def _estop_from(self, peer_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        await self._apply_estop(body, from_peer=peer_id)
        if body.get("id") and body["id"] == self.estop_state.get("id"):
            return {"ok": True, "detail": "Stopped." if self.estop_state["active"] else "Running again."}
        return {"ok": False, "detail": "a later stop or resume already applies there, or its clock is wrong"}

    async def _on_confirmation(self, peer_id: str, body: Dict[str, Any]) -> None:
        settled = self.control.settle(peer_id, str(body.get("control_id")), body.get("ok") is True,
                                      str(body.get("detail") or ""))
        if settled is None or settled[0] != P.TASK_CANCEL:
            return
        task = self.delegated.get(settled[1])
        if task is None or task.peer_id != peer_id or task.future.done():
            return
        if body.get("state") == "unknown":  # it never arrived there, or the device lost it
            self._finish(task, _failed(settled[1], "cancelled"))
        elif body.get("state") == "completed":  # the device knows this id: it answers with the stored result
            await self._deliver(task)

    async def _flush(self, peer_id: str) -> None:
        for control_id, msg_type, body in self.control.due(peer_id):  # before anything that could start work
            if not await self._send_decision(peer_id, control_id, msg_type, body):
                return
        box = self.outbox.get(peer_id)
        while box:
            msg_type, body = box.popleft()
            if not await self.send(peer_id, msg_type, body, queue_if_offline=True):
                return
        for task in list(self.delegated.values()):
            if task.peer_id == peer_id and not task.future.done() and (task.sent or not task.expired) \
                    and not self.control.cancelled(peer_id, task.request.task_id):
                await self._deliver(task)

    async def _deliver(self, task: DelegatedTask) -> bool:
        """Send a task if its device is reachable. Sending twice is harmless: the device recognises the id."""
        try:
            await self.send(task.peer_id, P.TASK_REQUEST, task.request.model_dump())
        except PeerUnavailable:
            return False
        task.sent = True
        if task.queued:
            self.queue.mark_sent(task.request.task_id)
        return True

    def _finish(self, task: DelegatedTask, result: Dict[str, Any]) -> None:
        if not task.future.done():
            task.future.set_result(result)
        if task.queued:
            self.queue.finish(task.request.task_id, result)
            self.delegated.pop(task.request.task_id, None)
            logger.warning("Task %s on %s: %s", task.request.task_id, task.peer_id,
                           "done" if result.get("success") else result.get("error"))

    async def _dispatch(self, peer: TrustedPeer, msg_type: str, body: Dict[str, Any]) -> None:
        pid = peer.device_id
        if msg_type == P.PING:
            live = {}
            if self.live_status is not None and peer.has_scope(Scope.STATUS):
                live = await asyncio.to_thread(self.live_status)
            live["estop"] = bool(self.estop_state.get("active"))
            await self.send(pid, P.PONG, {"rid": body.get("rid"), "ts": time.time(), "live": live})
        elif msg_type == P.HELLO:
            await self._on_hello(peer, body, None)
        elif msg_type == P.CHAT:
            await self._handle_chat(peer, body)
        elif msg_type == P.TASK_REQUEST:
            await self._handle_task_request(peer, body)
        elif msg_type == P.CAPABILITIES:
            self._store_advert(pid, body)
        elif msg_type in P.CONTROL_TYPES:
            await self._handle_decision(peer, msg_type, body)
        elif msg_type == P.CONTROL_ACK:
            await self._on_confirmation(pid, body)
        elif msg_type == P.MEMORY_PULL:
            await self._handle_memory_pull(peer, body)
        elif msg_type == P.MEMORY_PUSH:
            await self._handle_memory_push(peer, body)
        elif msg_type == P.TASK_STATE:
            # Under the asking device's own prefix, so it only learns about its own tasks.
            found = self.executor.state_of(f"{pid}/{body.get('task_id')}") if self.executor else {"state": "unknown"}
            state = TaskState(task_id=str(body.get("task_id")), **found)
            await self.send(pid, P.TASK_STATE_REPLY, {"rid": body.get("rid"), **state.model_dump()})
        elif msg_type in (P.PONG, P.CHAT_REPLY, P.MEMORY_CHANGES, P.TASK_STATE_REPLY):
            fut = self.pending.pop(str(body.get("rid")), None)
            if fut is not None and not fut.done():
                fut.set_result(body)
        elif msg_type in (P.TASK_UPDATE, P.TASK_RESULT):
            try:
                message = (TaskUpdate if msg_type == P.TASK_UPDATE else TaskResult)(**body)
            except ValidationError as exc:
                logger.warning("Ignoring malformed %s from %s: %s", msg_type, pid, exc)
                return
            if isinstance(message, TaskResult):  # also for a task we cancelled and no longer wait for
                self._withdraw_prompts(pid, message.task_id)
            task = self.delegated.get(message.task_id)
            if task is None or task.peer_id != pid:
                return
            if isinstance(message, TaskResult):
                self._finish(task, message.model_dump(exclude={"schema_version"}))
            elif task.on_output:
                task.on_output(message.stream, message.content)
        elif msg_type == P.APPROVAL_CHALLENGE:
            await self._handle_challenge(peer, body)
        elif msg_type == P.ERROR:
            self._handle_error(pid, body)

    def _handle_error(self, pid: str, body: Dict[str, Any]) -> None:
        logger.warning("Peer %s error [%s]: %s", pid, body.get("code"), body.get("message"))
        rid = body.get("rid")
        if rid and rid in self.pending and not self.pending[rid].done():
            self.pending.pop(rid).set_exception(MeshError(str(body.get("message"))))
        if body.get("control_id"):  # it refused the cancellation; the task itself goes on
            self.control.settle(pid, str(body["control_id"]), False, str(body.get("message")))
            return
        task = self.delegated.get(str(body.get("task_id")))
        if task and task.peer_id == pid and not task.future.done():
            self._finish(task, _failed(task.request.task_id, f"{body.get('code')}: {body.get('message')}"))

    # --- requests from peers --------------------------------------------------
    def _check_request(self, peer: TrustedPeer, request: TaskRequest) -> Optional[str]:
        """Why this request must not be considered at all, or None."""
        now = time.time()
        if request.source_device != peer.device_id:
            return "the request names a different sender"
        if request.target_device != self.device_id:
            return "the request is for a different device"
        if not verify_signature(peer.identity.signing_key, request.signature, request.signing_bytes()):
            return "bad signature"
        if request.created_at > now + CLOCK_SKEW_SECONDS:
            return "created in the future; check the clocks"
        if request.expires_at - request.created_at > MAX_TASK_LIFETIME_SECONDS:
            return "valid for too long"
        return None

    async def _handle_task_request(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        from agent.jarvis_agent.core.executor import DISPATCHABLE_TOOLS

        task_id = str(body.get("task_id") or "")

        async def refuse(code: str, message: str) -> None:
            logger.warning("Refused task %s from %s: %s", task_id, peer.device_id, message)
            await self.send(peer.device_id, P.ERROR, {"code": code, "task_id": task_id, "message": message})

        if self.executor is None:
            return await refuse("unsupported", "this node does not run tasks")
        try:
            request = TaskRequest(**body)
        except ValidationError as exc:
            return await refuse("invalid", "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                                     for e in exc.errors()[:3]))
        if self.control.was_cancelled_by(peer.device_id, request.task_id) \
                and self.executor.state_of(f"{peer.device_id}/{request.task_id}")["state"] == "unknown":
            return await refuse("cancelled", "it was cancelled before it arrived")
        problem = self._check_request(peer, request)
        if problem:
            return await refuse("invalid", problem)
        for step in request.steps:
            spec = DISPATCHABLE_TOOLS.get(step.tool)  # unknown tools are refused by the executor's allowlist
            needed = scope_for_operation(spec.action_type.value.lower()) if spec else None
            if needed is not None and not peer.has_scope(needed):
                return await refuse("forbidden", f"peer lacks scope '{needed.value}'")
        await self.executor.handle(_PeerChannel(self, peer.device_id), {
            "type": "task.dispatch", "task_id": f"{peer.device_id}/{request.task_id}",
            "steps": [s.model_dump() for s in request.steps], "project": request.project,
            "permissions": request.permissions, "timeout_seconds": request.timeout_seconds,
            "expires_at": request.expires_at, "origin": request.origin})

    async def _handle_chat(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        rid = body.get("rid")
        if "messages" in body:
            return await self._handle_generate(peer, body)
        if self.chat_handler is None:
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "unsupported", "message": "no model here"})
            return
        try:
            reply = await asyncio.to_thread(self.chat_handler, peer.device_id, str(body.get("message", ""))[:20_000])
            await self.send(peer.device_id, P.CHAT_REPLY, {"rid": rid, "reply": reply, "by": self.device_id})
        except Exception as exc:  # noqa: BLE001
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "chat_failed", "message": str(exc)})

    async def _handle_generate(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        """Text for one step of a plan that runs elsewhere. It only ever returns text."""
        rid, messages = body.get("rid"), body.get("messages")

        async def refuse(code: str, message: str) -> None:
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": code, "message": message})

        if self.generate_handler is None:
            return await refuse("unsupported", "no model here")
        if not peer.has_scope(Scope.DELEGATE):
            return await refuse("forbidden", "peer lacks scope 'delegate'")
        valid = isinstance(messages, list) and 0 < len(messages) <= 4 and all(
            isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] in ("system", "user")
            and isinstance(m["content"], str) for m in messages)
        if not valid or sum(len(m["content"]) for m in messages) > MAX_GENERATE_CHARS:
            return await refuse("invalid", "malformed or too long")
        model, think = body.get("model"), body.get("think")
        limits = {k: body[k] for k in GENERATE_LIMITS if type(body.get(k)) is int and 0 < body[k] <= MAX_ANSWER_TOKENS}
        try:
            text = await asyncio.to_thread(self.generate_handler, peer.device_id, messages,
                                           model if isinstance(model, str) else None,
                                           think if isinstance(think, bool) else None, **limits)
            await self.send(peer.device_id, P.CHAT_REPLY, {"rid": rid, "reply": text, "by": self.device_id})
        except Exception as exc:  # noqa: BLE001
            await refuse("generate_failed", str(exc)[:500])

    async def _handle_memory_pull(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        rid = body.get("rid")
        if self.memory_export is None:
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "unsupported", "message": "no memory here"})
            return
        reply = await asyncio.to_thread(self.memory_export, peer.device_id, body.get("have"))
        await self.send(peer.device_id, P.MEMORY_CHANGES, {"rid": rid, **reply})

    async def _handle_memory_push(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        rid = body.get("rid")
        events = body.get("events")
        if self.memory_apply is None or not isinstance(events, list):
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "unsupported", "message": "no memory here"})
            return
        stats = await asyncio.to_thread(self.memory_apply, peer.device_id, events[:P.MAX_SYNC_EVENTS])
        await self.send(peer.device_id, P.MEMORY_CHANGES, {"rid": rid, "stats": stats})

    async def _request(self, peer_id: str, msg_type: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        rid = uuid.uuid4().hex
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        if msg_type in (P.MEMORY_PULL, P.MEMORY_PUSH):
            self._syncing.setdefault(peer_id, set()).add(fut)
        try:
            await self.send(peer_id, msg_type, dict(body, rid=rid))
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(rid, None)
            self._syncing.get(peer_id, set()).discard(fut)

    async def pull_memory(self, peer_id: str, have: Dict[str, List[int]], timeout: float = 60.0) -> Dict[str, Any]:
        """{"events": what we lack, "more": whether there is more, "have": what the peer has}.
        Needs MEMORY_READ on that peer."""
        body = await self._request(peer_id, P.MEMORY_PULL, {"have": have}, timeout)
        if not isinstance(body.get("events"), list):
            raise MeshError("that device has an older version of JARVIS and cannot sync memory with this one")
        return body

    async def push_memory(self, peer_id: str, events: List[Dict[str, Any]], timeout: float = 60.0) -> Dict[str, int]:
        """Offer shared changes to a peer (needs MEMORY_WRITE on that peer)."""
        body = await self._request(peer_id, P.MEMORY_PUSH, {"events": events}, timeout)
        return body.get("stats") or {}

    async def _handle_challenge(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        """A peer running a task asks us (requester or owner device) to approve it."""
        if self.approval_handler is None:
            return  # no human here; the challenge times out and the task is declined
        try:
            request = ApprovalRequest(**body)
        except ValidationError as exc:
            logger.warning("Ignoring malformed approval request from %s: %s", peer.device_id, exc)
            return
        if request.action_hash != action_hash(request.tool_name, request.payload, request.task_id):
            logger.warning("Ignoring approval request from %s: it does not describe what would run", peer.device_id)
            return
        if request.error is None and self.control.answered(peer.device_id, request.approval_id):
            # Asked again after a lost connection, while the owner's answer was on its way: do not ask the owner twice.
            for control_id, msg_type, answer in self.control.due(peer.device_id):
                if msg_type == P.APPROVAL_RESOLVED and answer["approval_id"] == request.approval_id:
                    await self._send_decision(peer.device_id, control_id, msg_type, answer)
            return
        decision = await self.approval_handler(peer.device_id, body)
        if decision is None:
            return
        approved, pin = decision if isinstance(decision, tuple) else (decision, None)
        response = sign_approval(self.identity, request, bool(approved), pin)
        await self.send_control(peer.device_id, P.APPROVAL_RESOLVED, response.model_dump(), about=request.approval_id,
                                expires_at=request.expires_at)

    async def _handle_approval_answer(self, peer: TrustedPeer, body: Dict[str, Any]) -> Dict[str, Any]:
        if self.executor is None:
            return {"ok": False, "detail": "this device does not run tasks"}
        try:
            response = ApprovalResponse(**body)
        except ValidationError:
            logger.warning("Ignoring malformed approval answer from %s", peer.device_id)
            return {"ok": False, "detail": "malformed answer"}
        ok, problem = await self.executor.answer(peer.identity, response)
        if ok:
            return {"ok": True, "detail": "Accepted."}
        logger.warning("Approval answer from %s refused: %s", peer.device_id, problem)
        request = self.executor.open_request(response.approval_id)
        if request is not None and response.approved:  # still open, e.g. a mistyped PIN: ask again and say why
            await self._send_quiet(peer.device_id, P.APPROVAL_CHALLENGE, dict(request.model_dump(mode="json"),
                                                                             error=problem))
        return {"ok": False, "detail": problem}

    async def _broadcast_challenge(self, requester_id: str, challenge: Dict[str, Any]) -> None:
        """Owner devices (APPROVE scope) other than the requester also see the challenge."""
        challenge = dict(challenge, requester=requester_id)
        for pid in self.connected_peers():
            peer = self.trust.get(pid)
            if pid != requester_id and peer is not None and peer.has_scope(Scope.APPROVE):
                try:
                    await self.send(pid, P.APPROVAL_CHALLENGE, challenge)
                except MeshError:
                    pass

    # --- emergency stop -------------------------------------------------------
    async def emergency_stop(self, active: bool = True) -> Dict[str, Any]:
        state = {"active": active, "id": uuid.uuid4().hex, "ts": time.time(), "by": self.device_id}
        await self._apply_estop(state, from_peer=None)
        return dict(state, devices=await self._estop_report(active))

    async def _estop_report(self, active: bool) -> Dict[str, str]:
        """What each paired device confirmed, so nobody assumes that an unreachable device has stopped."""
        connected = set(self.connected_peers())

        async def check(pid: str) -> str:
            if pid not in connected:
                return "offline: will be told when it reconnects"
            offer = await self.probe(pid, timeout=3)
            if offer is None:
                return "no answer"
            if bool(offer.live.get("estop")) != active:
                return "did not accept it (this device may not approve there)"
            return "stopped" if active else "running"

        ids = [p.device_id for p in self.trust.list()]
        return dict(zip(ids, await asyncio.gather(*(check(i) for i in ids)), strict=True))

    async def _apply_estop(self, state: Dict[str, Any], from_peer: Optional[str]) -> bool:
        try:
            ts = float(state.get("ts") or 0)
            active = bool(state["active"])
            estop_id = str(state.get("id") or "")
        except (KeyError, TypeError, ValueError):
            return False
        if not estop_id or estop_id in self._seen_estops or ts <= float(self.estop_state.get("ts") or 0):
            return False
        if ts > time.time() + P.ESTOP_FUTURE_SKEW_SECONDS:
            return False  # refuse far-future timestamps that would pin the state forever
        self._seen_estops.add(estop_id)
        self.estop_state = {"active": active, "id": estop_id, "ts": ts, "by": state.get("by") or from_peer}
        self._save_estop()
        if self.executor is not None:
            self.executor.emergency_stop() if active else self.executor.resume()
        if active:
            self.control.withdraw("the emergency stop came first", msg_type=P.APPROVAL_RESOLVED)
            for task in list(self.delegated.values()):  # running there, or still waiting here for an offline device
                if not task.future.done():
                    await self.cancel_delegated(task.request.task_id)
        logger.warning("Emergency stop %s (by %s)", "ACTIVE" if active else "lifted", self.estop_state["by"])
        if self.on_estop:
            self.on_estop(dict(self.estop_state))
        if from_peer is None:  # the owner decided it here: every device has to confirm, also those offline now
            for peer in self.trust.list():
                await self.send_control(peer.device_id, P.ESTOP, dict(self.estop_state), about="")
            return True
        for pid in self.connected_peers():
            if pid != from_peer:
                await self._send_quiet(pid, P.ESTOP, dict(self.estop_state))
        return True

    async def _send_quiet(self, peer_id: str, msg_type: str, body: Dict[str, Any]) -> None:
        try:
            await self.send(peer_id, msg_type, body, queue_if_offline=True)
        except MeshError:
            pass

    # --- client API -----------------------------------------------------------
    async def ping(self, peer_id: str, timeout: float = 10.0) -> float:
        started = time.monotonic()
        await self._request(peer_id, P.PING, {}, timeout)
        return time.monotonic() - started

    async def probe(self, peer_id: str, timeout: float = 5.0) -> Optional[Offer]:
        """What a peer can do and how busy it is right now; None if it does not answer."""
        started = time.monotonic()
        try:
            body = await self._request(peer_id, P.PING, {}, timeout)
        except (MeshError, asyncio.TimeoutError):
            return None
        live = body.get("live")
        return Offer(peer_id, self.remote_capabilities.get(peer_id, {}), live if isinstance(live, dict) else {},
                     time.monotonic() - started)

    async def select_devices(self, need: Need, timeout: float = 5.0) -> tuple[List[Offer], Dict[str, str]]:
        """Connected, trusted devices able to do the work, best first, and why the others cannot."""
        ids = self.connected_peers()
        answers = await asyncio.gather(*(self.probe(pid, timeout) for pid in ids))
        ranked, refused = rank([a for a in answers if a is not None], need)
        refused.update({pid: "no answer" for pid, a in zip(ids, answers, strict=True) if a is None})
        return ranked, refused

    async def ask_best(self, message: str, *, min_ram_mb: int = 0, timeout: float = 300.0) -> Dict[str, Any]:
        """Ask the most capable device's model. A question has no side effects, so when a device fails the next
        one is asked. Raises PeerUnavailable when none could answer (the caller then uses its own model)."""
        ranked, problems = await self.select_devices(Need(chat=True, min_ram_mb=min_ram_mb))
        for offer in ranked:
            try:
                return {"reply": await self.ask(offer.device_id, message, timeout), "device": offer.device_id,
                        "skipped": problems}
            except (MeshError, asyncio.TimeoutError) as exc:
                problems[offer.device_id] = str(exc) or "timed out"
        raise PeerUnavailable(f"no device could answer: {problems or 'none connected'}")

    async def delegate_best(self, tool_name: str, arguments: Dict[str, Any], *, min_ram_mb: int = 0,
                            **kwargs: Any) -> Dict[str, Any]:
        """Run a task on the most suitable device. It is never moved to a second device once sent: the first
        one may already have started it."""
        ranked, problems = await self.select_devices(Need(tool=tool_name, min_ram_mb=min_ram_mb))
        if not ranked:
            raise PeerUnavailable(f"no suitable device: {problems or 'none connected'}")
        result = await self.delegate(ranked[0].device_id, tool_name, arguments, **kwargs)
        return dict(result, device=ranked[0].device_id)

    async def ask(self, peer_id: str, message: str, timeout: float = 300.0) -> str:
        """Ask a peer's model (needs CHAT scope on that peer)."""
        body = await self._request(peer_id, P.CHAT, {"message": message}, timeout)
        return str(body.get("reply", ""))

    async def generate(self, peer_id: str, messages: List[Dict[str, str]], model: Optional[str] = None,
                       timeout: float = 1800.0, think: Optional[bool] = None, **limits: int) -> str:
        """Have a peer's model write text, without its memory or chat history. `limits`: see GENERATE_LIMITS."""
        asked = {"messages": messages, "model": model, **({} if think is None else {"think": think}),
                 **limits}
        body = await self._request(peer_id, P.CHAT, asked, timeout)
        return str(body.get("reply", ""))

    async def run_local(self, tool: str, arguments: Dict[str, Any], *, project: Optional[str] = None,
                        origin: str = "owner", timeout_seconds: int = 600, task_id: Optional[str] = None,
                        on_output: Optional[Callable[[str, str], None]] = None) -> Dict[str, Any]:
        """Run one tool on this device, exactly as a request from a peer would run."""
        if self.executor is None:
            raise MeshError("this device does not run tasks")
        channel = _LocalChannel(self, on_output)
        full_id = f"{channel.prefix}{task_id or f't-{uuid.uuid4().hex}'}"
        permission = default_engine().tools.get(tool, "unknown")
        await self.executor.handle(channel, {
            "type": "task.dispatch", "task_id": full_id, "steps": [{"tool": tool, "arguments": arguments}],
            "project": project, "permissions": [permission], "timeout_seconds": timeout_seconds, "origin": origin})
        try:
            return await channel.result
        except asyncio.CancelledError:
            self.executor.cancel(full_id)
            raise

    async def task_state(self, peer_id: str, task_id: str, timeout: float = 15.0) -> Dict[str, Any]:
        """What a device did with a task we gave it (`TaskState`). Works for this device as well."""
        if peer_id == self.device_id:
            return self.executor.state_of(f"{peer_id}/{task_id}") if self.executor else {"state": "unknown"}
        body = await self._request(peer_id, P.TASK_STATE, {"task_id": task_id}, timeout)
        try:
            found = TaskState(**{k: v for k, v in body.items() if k != "rid"}).model_dump()
        except ValidationError as exc:
            raise MeshError("malformed answer about a task") from exc
        if found["completion"] is not None:
            found["completion"]["task_id"] = task_id
        return found

    def build_request(self, peer_id: str, steps: List[TaskStep], *, lifetime: float, task_id: Optional[str] = None,
                      task_type: str = "command", project: Optional[str] = None, timeout_seconds: int = 600,
                      origin: str = "owner") -> TaskRequest:
        """A signed request. Its permissions are exactly what its steps need."""
        if self.estop_state.get("active"):
            raise MeshError("emergency stop is active")
        if self.trust.get(peer_id) is None:
            raise MeshError(f"{peer_id} is not a trusted peer")
        now = time.time()
        tools = default_engine().tools
        try:
            request = TaskRequest(
                task_id=task_id or f"t-{uuid.uuid4().hex}", source_device=self.device_id, target_device=peer_id,
                task_type=task_type, project=project, steps=steps,
                permissions=sorted({tools.get(s.tool, "unknown") for s in steps}), timeout_seconds=timeout_seconds,
                created_at=now, expires_at=now + min(lifetime, MAX_TASK_LIFETIME_SECONDS), origin=origin)
        except ValidationError as exc:
            raise MeshError(f"invalid task: {exc.errors()[0]['msg']}") from exc
        # Signed as it will arrive, so number formatting cannot differ between the two devices.
        request = TaskRequest.model_validate_json(request.model_dump_json())
        request.signature = self.identity.sign(request.signing_bytes())
        return request

    async def delegate(self, peer_id: str, tool_name: str, arguments: Dict[str, Any], *,
                       timeout_seconds: int = 600, on_output: Optional[Callable[[str, str], None]] = None,
                       wait_timeout: Optional[float] = None, task_id: Optional[str] = None,
                       project: Optional[str] = None, **fields: Any) -> Dict[str, Any]:
        """Run one tool on a peer and wait for the result."""
        return await self.run_steps(peer_id, [TaskStep(tool=tool_name, arguments=arguments)], on_output=on_output,
                                    wait_timeout=wait_timeout, task_id=task_id, project=project,
                                    timeout_seconds=timeout_seconds, **fields)

    async def run_steps(self, peer_id: str, steps: List[TaskStep], *,
                        on_output: Optional[Callable[[str, str], None]] = None, wait_timeout: Optional[float] = None,
                        timeout_seconds: int = 600, **fields: Any) -> Dict[str, Any]:
        """Run steps in order on a peer and wait for the result.

        Survives link drops: the request is sent again on reconnect, and the peer runs a task id at most once.
        """
        wait = wait_timeout or timeout_seconds * len(steps) + 600
        # When the request expires nobody is waiting any more, so a device that was offline must not start it.
        request = self.build_request(peer_id, steps, lifetime=wait, timeout_seconds=timeout_seconds, **fields)
        task = DelegatedTask(request, asyncio.get_running_loop().create_future(), on_output)
        self.delegated[request.task_id] = task
        try:
            await self._deliver(task)
            return await asyncio.wait_for(asyncio.shield(task.future), wait)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            await self.cancel_delegated(request.task_id)
            raise
        finally:
            self.delegated.pop(request.task_id, None)

    async def submit(self, peer_id: str, steps: List[TaskStep], *, expires_in: float = QUEUE_SECONDS,
                     on_output: Optional[Callable[[str, str], None]] = None, **fields: Any) -> Dict[str, Any]:
        """Hand over a task without waiting. If the device is offline the task waits on disk and is delivered when it
        reconnects, unless it expires first. Returns what to tell the user; the result appears in `queue`."""
        request = self.build_request(peer_id, steps, lifetime=expires_in, **fields)
        task = DelegatedTask(request, asyncio.get_running_loop().create_future(), on_output, queued=True)
        self.queue.add(request)
        self.delegated[request.task_id] = task
        delivered = await self._deliver(task)
        peer = self.trust.get(peer_id)
        name = peer.identity.name if peer else peer_id
        until = time.strftime("%d %b %H:%M", time.localtime(request.expires_at))
        return {"task_id": request.task_id, "device": peer_id, "queued": not delivered,
                "expires_at": request.expires_at,
                "message": f"Sent to {name}." if delivered else
                f"{name} is offline. The task is waiting here and will be sent when it reconnects, until {until}."}

    async def cancel_delegated(self, task_id: str) -> bool:
        task = self.delegated.get(task_id)
        if task is None:
            return await self._stop_app(task_id)
        if not task.sent:  # it never left this device: just forget it
            self._finish(task, _failed(task_id, "cancelled"))
        else:
            await self._cancel_on(task.peer_id, task_id)
        return True

    async def _stop_app(self, task_id: str) -> bool:
        """End a project that was started by a finished task and is still running."""
        device = self.apps.pop(task_id, None)
        if device is None:
            return False
        if device == self.device_id:
            return self.executor.cancel(f"{device}/{task_id}")
        await self._cancel_on(device, task_id)
        return True

    async def _cancel_on(self, peer_id: str, task_id: str) -> None:
        try:
            await self.send_control(peer_id, P.TASK_CANCEL, {"task_id": task_id}, about=task_id)
        except MeshError:
            logger.warning("Task %s cannot be cancelled: %s is no longer paired", task_id, peer_id)

    # --- pairing (joiner side) ------------------------------------------------
    async def pair_with(self, address: str, code: str, issuer: Optional[PublicIdentity] = None) -> TrustedPeer:
        """Pair with a node that shows `code`. Both sides end up trusting each other's certificate.

        `issuer` comes from a scanned QR code when available. Otherwise the other side is unknown until it proves
        that it knows the code for the certificate it presented.
        """
        target = P.parse_address(address)
        if target is None:
            raise MeshError(f"bad address {address!r}")
        async with ws_connect(P.ws_url(*target), ssl=pairing_context(), open_timeout=10) as ws:
            async def ask(message: Dict[str, Any], expected: str) -> Dict[str, Any]:
                await ws.send(json.dumps(message))
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                if not isinstance(reply, dict) or reply.get("type") != expected:
                    raise PairingError("the other device refused the pairing code")
                return reply

            try:
                certificate = ssl.DER_cert_to_PEM_cert(peer_certificate(ws) or b"")
                key = signing_key_of(certificate)
                if issuer is not None and issuer.signing_key != key:
                    raise PairingError("a different device answered than the one in the QR code")
                pake, start = self.pairing.start(code, key)
                reply = await ask({"type": P.PAIR_START, **start}, P.PAIR_REPLY)
                session, confirm = self.pairing.confirm(pake, start, reply, certificate)
                accepted = await ask({"type": P.PAIR_CONFIRM, **confirm}, P.PAIR_ACCEPT)
            except (TLSIdentityError, ConnectionClosed, ValueError) as exc:
                raise PairingError(f"pairing failed: {exc}") from exc
        peer = self.pairing.complete(session, accepted, address)
        self._accept_certificate(peer)
        logger.warning("Paired with %s (%s) fingerprint %s SAS %s", peer.identity.name, peer.device_id,
                       fingerprint(peer.identity.signing_key), short_auth_string(self.identity.public, peer.identity))
        return peer


__all__ = ["PeerNode", "sign_approval", "MeshError", "PeerUnavailable"]
