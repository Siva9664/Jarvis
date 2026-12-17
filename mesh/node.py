"""A JARVIS peer node: listens, dials, pairs, delegates — no hub required.

Security model
--------------
* Transport is plain WebSocket; confidentiality and integrity come from the
  envelope layer, so it is safe over LAN, Wi-Fi or Tailscale alike.
* Session frames are signed by the sender and ECIES-encrypted to the
  recipient. The message type travels *inside* the ciphertext.
* Every frame is checked against the trust store when it arrives, so a
  revoked peer is cut off mid-session, and a link is pinned to the peer that
  authenticated on it.
* Requests need scopes (`mesh.protocol.REQUIRED_SCOPES`); tasks additionally
  pass the executor's allowlist, SafetyManager and owner approval.
* Freshness + nonce replay guard on every frame.

Resilience
----------
* Outbound links to trusted peers redial forever with jittered backoff.
* Messages for a disconnected peer wait in a bounded outbox and are flushed
  on reconnect; unfinished delegated tasks are re-dispatched on reconnect and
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
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Set

from websockets.asyncio.client import connect as ws_connect
from websockets.asyncio.server import serve as ws_serve
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from mesh import protocol as P
from security.envelope import EnvelopeError, ReplayGuard, open_envelope, seal
from security.identity import DeviceIdentity, PublicIdentity, fingerprint
from security.pairing import PairingError, PairingManager, short_auth_string
from security.scopes import Scope, scope_for_operation
from security.trust import TrustedPeer, TrustStore

logger = logging.getLogger("jarvis.mesh")

ChatHandler = Callable[[str, str], str]  # (peer_id, message) -> reply
ApprovalHandler = Callable[[str, Dict[str, Any]], Awaitable[Optional[bool]]]


class MeshError(RuntimeError):
    pass


class PeerUnavailable(MeshError):
    pass


@dataclass
class Link:
    peer_id: str
    ws: Any
    outbound: bool
    opened_at: float = field(default_factory=time.time)


@dataclass
class DelegatedTask:
    peer_id: str
    message: Dict[str, Any]
    future: asyncio.Future
    on_output: Optional[Callable[[str, str], None]] = None


class _PeerChannel:
    """Executor channel that seals messages to one peer and maps task ids back."""

    def __init__(self, node: "PeerNode", peer_id: str):
        self.node = node
        self.peer_id = peer_id
        self.prefix = f"{peer_id}/"

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        if isinstance(msg.get("task_id"), str) and msg["task_id"].startswith(self.prefix):
            msg["task_id"] = msg["task_id"][len(self.prefix):]
        msg_type = msg.pop("type")
        if msg_type == P.APPROVAL_CHALLENGE:
            await self.node._broadcast_challenge(self.peer_id, msg)
        await self.node.send(self.peer_id, msg_type, msg, queue_if_offline=True)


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
        capabilities: Optional[Dict[str, Any]] = None,
        on_estop: Optional[Callable[[Dict[str, Any]], None]] = None,
        memory_export: Optional[Callable[[str, float], List[Dict[str, Any]]]] = None,
        memory_apply: Optional[Callable[[str, List[Dict[str, Any]]], Dict[str, int]]] = None,
    ):
        self.identity = identity
        self.trust = trust
        self.host = host
        self.port = port
        self.executor = executor
        self.chat_handler = chat_handler
        self.capabilities = capabilities or {}
        self.on_estop = on_estop
        self.memory_export = memory_export  # (peer_id, since) -> shared records only
        self.memory_apply = memory_apply  # (peer_id, records) -> merge stats (records are screened there)
        self.pairing = PairingManager(identity, trust)
        self.replay = ReplayGuard()
        self.links: Dict[str, List[Link]] = {}
        self.outbox: Dict[str, Deque[tuple]] = {}
        self.remote_capabilities: Dict[str, Dict[str, Any]] = {}
        self.delegated: Dict[str, DelegatedTask] = {}
        self.pending: Dict[str, asyncio.Future] = {}
        self.approval_handler: Optional[ApprovalHandler] = None
        self.estop_state: Dict[str, Any] = {"active": False, "id": None, "ts": 0.0, "by": None}
        self._seen_estops: Set[str] = set()
        self._dialers: Dict[str, asyncio.Task] = {}
        self._server = None
        self._connected_events: Dict[str, asyncio.Event] = {}
        self.running = False

    # --- lifecycle ------------------------------------------------------------
    @property
    def device_id(self) -> str:
        return self.identity.device_id

    async def start(self) -> None:
        self.running = True
        self._server = await ws_serve(self._serve_conn, self.host, self.port, max_size=P.MAX_FRAME_BYTES,
                                      ping_interval=20, ping_timeout=20)
        self.port = self._server.sockets[0].getsockname()[1]
        logger.info("Mesh node %s listening on %s:%s", self.device_id, self.host, self.port)

    async def stop(self) -> None:
        self.running = False
        for task in self._dialers.values():
            task.cancel()
        await asyncio.gather(*self._dialers.values(), return_exceptions=True)
        self._dialers.clear()
        for links in list(self.links.values()):
            for link in list(links):
                await link.ws.close()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        for fut in list(self.pending.values()) + [d.future for d in self.delegated.values()]:
            if not fut.done():
                fut.set_exception(PeerUnavailable("node stopped"))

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
    def _seal(self, peer: PublicIdentity, msg_type: str, body: Dict[str, Any]) -> str:
        return json.dumps(seal(self.identity, "mesh", {"t": msg_type, "b": body}, recipient=peer, encrypt=True))

    def _open(self, raw: Any, expect_peer: Optional[str] = None) -> tuple[TrustedPeer, str, Dict[str, Any]]:
        try:
            env = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise EnvelopeError("malformed frame") from exc
        if not isinstance(env, dict) or "enc" not in env:
            raise EnvelopeError("session frames must be encrypted")
        sender_id = str(env.get("from"))
        if expect_peer is not None and sender_id != expect_peer:
            raise EnvelopeError("frame from a different peer on a pinned link")
        peer = self.trust.get(sender_id)
        if peer is None:
            raise EnvelopeError("sender is not trusted (unknown or revoked)")
        body = open_envelope(env, peer.identity, self.identity, self.replay)
        msg_type, inner = body.get("t"), body.get("b")
        if not isinstance(msg_type, str) or not isinstance(inner, dict):
            raise EnvelopeError("malformed body")
        return peer, msg_type, inner

    async def send(self, peer_id: str, msg_type: str, body: Dict[str, Any], queue_if_offline: bool = False) -> bool:
        """Send to a trusted peer over any live link. Returns False if queued or dropped."""
        peer = self.trust.get(peer_id)
        if peer is None:
            raise MeshError(f"{peer_id} is not a trusted peer")
        frame = self._seal(peer.identity, msg_type, body)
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
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=15)
        except (asyncio.TimeoutError, ConnectionClosed):
            return
        try:
            first = json.loads(raw)
        except ValueError:
            await ws.close(1008, "malformed")
            return
        if isinstance(first, dict) and first.get("type") == P.IDENTITY_GET and "sig" not in first:
            await ws.send(json.dumps(seal(self.identity, P.IDENTITY, {"identity": self.identity.public.to_dict(),
                                                                     "mesh_version": P.MESH_VERSION},
                                          encrypt=False)))
            await ws.close()
            return
        if isinstance(first, dict) and first.get("type") == P.PAIR_REQUEST:
            await self._handle_pair_request(ws, first, address)
            return
        try:
            peer, msg_type, body = self._open(raw)
        except EnvelopeError as exc:
            logger.warning("Rejected connection from %s: %s", address, exc)
            await ws.close(1008, "unauthenticated")
            return
        if msg_type != P.HELLO or not P.allowed(peer.has_scope, P.HELLO):
            await ws.close(1008, "hello required")
            return
        link = Link(peer.device_id, ws, outbound=False)
        await self.send_hello(peer.device_id, ws)
        await self._on_hello(peer, body, address)
        await self._run_link(link)

    async def _handle_pair_request(self, ws, env: Dict[str, Any], address: Optional[str]) -> None:
        try:
            body = env.get("body") or {}
            joiner = PublicIdentity.from_dict(body.get("joiner") or {})
            if env.get("from") != joiner.device_id:
                raise PairingError("sender mismatch")
            open_envelope(env, joiner, self.identity, self.replay)
            peer, confirmation = self.pairing.accept_request(body.get("joiner"), str(body.get("proof")),
                                                            body.get("signature"), address=None)
        except (PairingError, EnvelopeError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Pairing request from %s refused: %s", address, exc)
            await ws.send(json.dumps(seal(self.identity, P.PAIR_REJECT, {"reason": "pairing refused"},
                                          encrypt=False)))
            await ws.close()
            return
        logger.warning("Paired with %s (%s) scopes=%s SAS=%s", peer.identity.name, peer.device_id,
                       sorted(s.value for s in peer.scopes), short_auth_string(self.identity.public, peer.identity))
        await ws.send(json.dumps(seal(self.identity, P.PAIR_ACCEPT, {
            "issuer": self.identity.public.to_dict(),
            "confirmation": confirmation,
            "granted_scopes": sorted(s.value for s in peer.scopes),
        }, recipient=peer.identity, encrypt=True)))
        await ws.close()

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
            try:
                async with ws_connect(P.ws_url(*target), max_size=P.MAX_FRAME_BYTES, open_timeout=10,
                                      ping_interval=20, ping_timeout=20) as ws:
                    await self.send_hello(peer_id, ws)
                    raw = await asyncio.wait_for(ws.recv(), timeout=15)
                    peer, msg_type, body = self._open(raw, expect_peer=peer_id)
                    if msg_type != P.HELLO:
                        raise EnvelopeError("expected hello")
                    attempt = 0
                    await self._on_hello(peer, body, None)
                    await self._run_link(Link(peer_id, ws, outbound=True))
            except asyncio.CancelledError:
                raise
            except (OSError, asyncio.TimeoutError, ConnectionClosed, InvalidHandshake, EnvelopeError) as exc:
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
        await ws.send(self._seal(peer.identity, P.HELLO, {
            "capabilities": self.capabilities,
            "estop": self.estop_state,
            "mesh_version": P.MESH_VERSION,
        }))

    async def _on_hello(self, peer: TrustedPeer, body: Dict[str, Any], address: Optional[str]) -> None:
        caps = body.get("capabilities")
        self.remote_capabilities[peer.device_id] = caps if isinstance(caps, dict) else {}
        self.trust.touch(peer.device_id)
        estop = body.get("estop")
        if isinstance(estop, dict) and peer.has_scope(Scope.APPROVE):
            await self._apply_estop(estop, from_peer=peer.device_id)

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
                    peer, msg_type, body = self._open(raw, expect_peer=link.peer_id)
                except EnvelopeError as exc:
                    logger.warning("Dropping frame on link %s: %s", link.peer_id, exc)
                    if self.trust.get(link.peer_id) is None:
                        await link.ws.close(1008, "revoked")
                        return
                    continue
                if not P.allowed(peer.has_scope, msg_type):
                    await self.send(peer.device_id, P.ERROR, {"code": "forbidden", "request": msg_type,
                                                              "task_id": body.get("task_id"), "rid": body.get("rid"),
                                                              "message": f"missing scope for {msg_type}"})
                    continue
                try:
                    await self._dispatch(peer, msg_type, body)
                except Exception:  # noqa: BLE001 - one bad message must not kill the link
                    logger.exception("Error handling %s from %s", msg_type, peer.device_id)
        except ConnectionClosed:
            pass
        finally:
            links.remove(link)
            if not links:
                self._connected_events.pop(link.peer_id, None)
            logger.info("Link down: %s", link.peer_id)

    async def _flush(self, peer_id: str) -> None:
        box = self.outbox.get(peer_id)
        while box:
            msg_type, body = box.popleft()
            if not await self.send(peer_id, msg_type, body, queue_if_offline=True):
                return
        for task in list(self.delegated.values()):
            if task.peer_id == peer_id and not task.future.done():
                await self.send(peer_id, P.TASK_DISPATCH, task.message, queue_if_offline=True)

    async def _dispatch(self, peer: TrustedPeer, msg_type: str, body: Dict[str, Any]) -> None:
        pid = peer.device_id
        if msg_type == P.PING:
            await self.send(pid, P.PONG, {"rid": body.get("rid"), "ts": time.time()})
        elif msg_type == P.HELLO:
            await self._on_hello(peer, body, None)
        elif msg_type == P.CHAT:
            await self._handle_chat(peer, body)
        elif msg_type == P.TASK_DISPATCH:
            await self._handle_task_dispatch(peer, body)
        elif msg_type == P.TASK_CANCEL:
            if self.executor is not None:
                self.executor.cancel(f"{pid}/{body.get('task_id')}")
        elif msg_type == P.APPROVAL_RESOLVED:
            if self.executor is not None:
                self.executor.resolve_approval(str(body.get("approval_id")), bool(body.get("approved")))
        elif msg_type == P.ESTOP:
            await self._apply_estop(body, from_peer=pid)
        elif msg_type == P.MEMORY_PULL:
            await self._handle_memory_pull(peer, body)
        elif msg_type == P.MEMORY_PUSH:
            await self._handle_memory_push(peer, body)
        elif msg_type in (P.PONG, P.CHAT_REPLY, P.MEMORY_CHANGES):
            fut = self.pending.pop(str(body.get("rid")), None)
            if fut is not None and not fut.done():
                fut.set_result(body)
        elif msg_type == P.TASK_OUTPUT:
            task = self.delegated.get(str(body.get("task_id")))
            if task and task.peer_id == pid and task.on_output:
                task.on_output(str(body.get("stream")), str(body.get("content")))
        elif msg_type == P.TASK_COMPLETED:
            task = self.delegated.get(str(body.get("task_id")))
            if task and task.peer_id == pid and not task.future.done():
                task.future.set_result(body)
        elif msg_type == P.APPROVAL_CHALLENGE:
            await self._handle_challenge(peer, body)
        elif msg_type == P.ERROR:
            self._handle_error(pid, body)

    def _handle_error(self, pid: str, body: Dict[str, Any]) -> None:
        logger.warning("Peer %s error [%s]: %s", pid, body.get("code"), body.get("message"))
        rid = body.get("rid")
        if rid and rid in self.pending and not self.pending[rid].done():
            self.pending.pop(rid).set_exception(MeshError(str(body.get("message"))))
        task = self.delegated.get(str(body.get("task_id")))
        if task and task.peer_id == pid and not task.future.done():
            task.future.set_result({"type": P.TASK_COMPLETED, "task_id": body.get("task_id"), "success": False,
                                    "result": {}, "error": f"{body.get('code')}: {body.get('message')}"})

    # --- requests from peers --------------------------------------------------
    async def _handle_task_dispatch(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        from agent.jarvis_agent.core.executor import DISPATCHABLE_TOOLS

        task_id = str(body.get("task_id") or "")
        spec = DISPATCHABLE_TOOLS.get(str(body.get("tool_name")))
        if self.executor is None or not task_id:
            await self.send(peer.device_id, P.ERROR, {"code": "unsupported", "task_id": task_id,
                                                      "message": "this node does not run tasks"})
            return
        if spec is not None:
            needed = scope_for_operation(spec.action_type.value.lower())
            if not peer.has_scope(needed):
                await self.send(peer.device_id, P.ERROR, {"code": "forbidden", "task_id": task_id,
                                                          "message": f"peer lacks scope '{needed.value}'"})
                return
        # Unknown tools are refused by the executor's allowlist with a proper completion.
        message = dict(body, type=P.TASK_DISPATCH, task_id=f"{peer.device_id}/{task_id}")
        await self.executor.handle(_PeerChannel(self, peer.device_id), message)

    async def _handle_chat(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        rid = body.get("rid")
        if self.chat_handler is None:
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "unsupported", "message": "no model here"})
            return
        try:
            reply = await asyncio.to_thread(self.chat_handler, peer.device_id, str(body.get("message", ""))[:20_000])
            await self.send(peer.device_id, P.CHAT_REPLY, {"rid": rid, "reply": reply, "by": self.device_id})
        except Exception as exc:  # noqa: BLE001
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "chat_failed", "message": str(exc)})

    async def _handle_memory_pull(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        rid = body.get("rid")
        if self.memory_export is None:
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "unsupported", "message": "no memory here"})
            return
        try:
            since = float(body.get("since") or 0.0)
        except (TypeError, ValueError):
            since = 0.0
        records = await asyncio.to_thread(self.memory_export, peer.device_id, since)
        await self.send(peer.device_id, P.MEMORY_CHANGES, {"rid": rid, "records": records[:P.MAX_SYNC_RECORDS],
                                                           "more": len(records) > P.MAX_SYNC_RECORDS})

    async def _handle_memory_push(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        rid = body.get("rid")
        records = body.get("records")
        if self.memory_apply is None or not isinstance(records, list):
            await self.send(peer.device_id, P.ERROR, {"rid": rid, "code": "unsupported", "message": "no memory here"})
            return
        stats = await asyncio.to_thread(self.memory_apply, peer.device_id, records[:P.MAX_SYNC_RECORDS])
        await self.send(peer.device_id, P.MEMORY_CHANGES, {"rid": rid, "stats": stats})

    async def _request(self, peer_id: str, msg_type: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        rid = uuid.uuid4().hex
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        try:
            await self.send(peer_id, msg_type, dict(body, rid=rid))
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(rid, None)

    async def pull_memory(self, peer_id: str, since: float = 0.0, timeout: float = 60.0) -> List[Dict[str, Any]]:
        """A peer's shared memory changes (needs MEMORY_READ on that peer)."""
        body = await self._request(peer_id, P.MEMORY_PULL, {"since": since}, timeout)
        records = body.get("records")
        return records if isinstance(records, list) else []

    async def push_memory(self, peer_id: str, records: List[Dict[str, Any]], timeout: float = 60.0) -> Dict[str, int]:
        """Offer our shared changes to a peer (needs MEMORY_WRITE on that peer)."""
        body = await self._request(peer_id, P.MEMORY_PUSH, {"records": records}, timeout)
        return body.get("stats") or {}

    async def _handle_challenge(self, peer: TrustedPeer, body: Dict[str, Any]) -> None:
        """A peer running a task asks us (requester or owner device) to approve it."""
        if self.approval_handler is None:
            return  # no human here; the challenge times out and the task is declined
        decision = await self.approval_handler(peer.device_id, body)
        if decision is None:
            return
        target = str(body.get("executor") or peer.device_id)
        if self.trust.get(target) is None:
            return
        await self.send(target, P.APPROVAL_RESOLVED, {"approval_id": body.get("approval_id"),
                                                      "approved": bool(decision)}, queue_if_offline=True)

    async def _broadcast_challenge(self, requester_id: str, challenge: Dict[str, Any]) -> None:
        """Owner devices (APPROVE scope) other than the requester also see the challenge."""
        challenge = dict(challenge, executor=self.device_id, requester=requester_id)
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
        return state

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
        if self.executor is not None:
            self.executor.emergency_stop() if active else self.executor.resume()
        if active:
            for task in self.delegated.values():
                if not task.future.done():
                    await self._send_quiet(task.peer_id, P.TASK_CANCEL, {"task_id": task.message["task_id"]})
        logger.warning("Emergency stop %s (by %s)", "ACTIVE" if active else "lifted", self.estop_state["by"])
        if self.on_estop:
            self.on_estop(dict(self.estop_state))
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
        rid = uuid.uuid4().hex
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        started = time.monotonic()
        try:
            await self.send(peer_id, P.PING, {"rid": rid})
            await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(rid, None)
        return time.monotonic() - started

    async def ask(self, peer_id: str, message: str, timeout: float = 300.0) -> str:
        """Ask a peer's model (needs CHAT scope on that peer)."""
        rid = uuid.uuid4().hex
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        try:
            await self.send(peer_id, P.CHAT, {"rid": rid, "message": message})
            body = await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(rid, None)
        return str(body.get("reply", ""))

    async def delegate(self, peer_id: str, tool_name: str, arguments: Dict[str, Any], *,
                       timeout_seconds: int = 600, on_output: Optional[Callable[[str, str], None]] = None,
                       wait_timeout: Optional[float] = None, task_id: Optional[str] = None) -> Dict[str, Any]:
        """Run a task on a peer and wait for its completion message.

        Survives link drops: the dispatch is re-sent on reconnect and the
        peer's dedupe guarantees it runs at most once.
        """
        if self.estop_state.get("active"):
            raise MeshError("emergency stop is active")
        if self.trust.get(peer_id) is None:
            raise MeshError(f"{peer_id} is not a trusted peer")
        task_id = task_id or f"t-{uuid.uuid4().hex}"
        message = {"task_id": task_id, "tool_name": tool_name, "arguments": arguments,
                   "timeout_seconds": timeout_seconds}
        fut = asyncio.get_running_loop().create_future()
        self.delegated[task_id] = DelegatedTask(peer_id, message, fut, on_output)
        try:
            await self.send(peer_id, P.TASK_DISPATCH, message, queue_if_offline=True)
            return await asyncio.wait_for(fut, wait_timeout or timeout_seconds + 600)
        finally:
            self.delegated.pop(task_id, None)

    async def cancel_delegated(self, task_id: str) -> None:
        task = self.delegated.get(task_id)
        if task:
            await self.send(task.peer_id, P.TASK_CANCEL, {"task_id": task_id}, queue_if_offline=True)

    async def resolve_approval(self, executor_id: str, approval_id: str, approved: bool) -> None:
        await self.send(executor_id, P.APPROVAL_RESOLVED, {"approval_id": approval_id, "approved": approved},
                        queue_if_offline=True)

    # --- pairing (joiner side) ------------------------------------------------
    @staticmethod
    async def fetch_identity(address: str) -> PublicIdentity:
        """Learn a node's public identity. Unauthenticated: pairing confirms it."""
        target = P.parse_address(address)
        if target is None:
            raise MeshError(f"bad address {address!r}")
        async with ws_connect(P.ws_url(*target), open_timeout=10) as ws:
            await ws.send(json.dumps({"type": P.IDENTITY_GET}))
            env = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        ident = PublicIdentity.from_dict((env.get("body") or {}).get("identity") or {})
        open_envelope(env, ident, None, None)  # self-signed: proves key possession only
        return ident

    async def pair_with(self, address: str, code: str, issuer: Optional[PublicIdentity] = None) -> TrustedPeer:
        """Join a node that showed `code`. Both sides end up trusting each other.

        `issuer` comes from a scanned QR code when available; otherwise it is
        fetched over the network and the issuer's confirmation MAC is what
        proves it is the device that displayed the code.
        """
        issuer = issuer or await self.fetch_identity(address)
        target = P.parse_address(address)
        request = self.pairing.build_request(code, issuer)
        env = seal(self.identity, P.PAIR_REQUEST, request, recipient=issuer, encrypt=False)
        async with ws_connect(P.ws_url(*target), open_timeout=10) as ws:
            await ws.send(json.dumps(env))
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
        if reply.get("type") == P.PAIR_REJECT or "enc" not in reply:
            raise PairingError("the other device refused the pairing code")
        body = open_envelope(reply, issuer, self.identity, self.replay)
        if body.get("issuer") != issuer.to_dict():
            raise PairingError("issuer identity changed during pairing")
        peer = self.pairing.complete_as_joiner({"issuer": issuer.to_dict(), "address": address},
                                               code=code, confirmation=body.get("confirmation"))
        logger.warning("Paired with %s (%s) fingerprint %s SAS %s", issuer.name, issuer.device_id,
                       fingerprint(issuer.signing_key), short_auth_string(self.identity.public, issuer))
        return peer


__all__ = ["PeerNode", "MeshError", "PeerUnavailable"]
