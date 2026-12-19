"""Mesh message types, scope requirements and shared helpers.

Links are WebSockets over mutual TLS (`security.tls`). A connection without a
client certificate may only pair. On a paired link every frame is
`{"t": type, "b": body}`, its sender is the device that owns the certificate,
and that device must still be in the trust store when the frame arrives.
"""

from __future__ import annotations

import random
from typing import Dict, Optional, Set

from security.scopes import Scope

MESH_VERSION = 2
DEFAULT_MESH_PORT = 47470
MAX_FRAME_BYTES = 4 * 2**20
OUTBOX_LIMIT = 500
ESTOP_FUTURE_SKEW_SECONDS = 300.0

# Pre-trust frames
PAIR_START = "pair.start"
PAIR_REPLY = "pair.reply"
PAIR_CONFIRM = "pair.confirm"
PAIR_ACCEPT = "pair.accept"
PAIR_REJECT = "pair.reject"

# Session frames
HELLO = "hello"
PING = "ping"
PONG = "pong"
CHAT = "chat"
CHAT_REPLY = "chat.reply"
ESTOP = "estop"
ERROR = "error"
MEMORY_PULL = "memory.pull"  # ask a peer for shared memory events we lack: {"have": {log: [upto, ...]}}
MEMORY_PUSH = "memory.push"  # offer a peer shared memory events it lacks
MEMORY_CHANGES = "memory.changes"  # reply to a pull (events, more, have) or a push (merge stats)

CAPABILITIES = "capabilities"  # CapabilityAdvert

# Schemas: shared/protocols.py TaskRequest, TaskUpdate, TaskResult, TaskState, ApprovalRequest, ApprovalResponse
TASK_REQUEST = "task.request"
TASK_CANCEL = "task.cancel"
TASK_STATE = "task.state"  # what became of a task I sent you?
TASK_STATE_REPLY = "task.state_reply"
TASK_UPDATE = "task.update"
TASK_RESULT = "task.result"
APPROVAL_CHALLENGE = "approval.challenge"
APPROVAL_RESOLVED = "approval.resolved"

# The owner's decisions. They carry a `control_id`, are kept until confirmed and may arrive more than once.
CONTROL_TYPES = {ESTOP, TASK_CANCEL, APPROVAL_RESOLVED}
CONTROL_ACK = "control.ack"  # {control_id, ok, detail, state}: what the device did with such a decision

# Scopes a peer must hold to *send* each request type. Any of the listed
# scopes is enough (ADMIN always is, via TrustedPeer.has_scope).
REQUIRED_SCOPES: Dict[str, Set[Scope]] = {
    HELLO: {Scope.STATUS, Scope.CHAT, Scope.DELEGATE, Scope.APPROVE},
    PING: {Scope.STATUS, Scope.CHAT, Scope.DELEGATE, Scope.APPROVE},
    CHAT: {Scope.CHAT},
    TASK_REQUEST: {Scope.DELEGATE},
    TASK_STATE: {Scope.DELEGATE},
    TASK_CANCEL: {Scope.DELEGATE, Scope.APPROVE},
    APPROVAL_RESOLVED: {Scope.APPROVE},
    ESTOP: {Scope.APPROVE},
    MEMORY_PULL: {Scope.MEMORY_READ},
    MEMORY_PUSH: {Scope.MEMORY_WRITE},
}

# Replies to requests *we* made: accepted from any trusted peer, but only
# matched against our own outstanding requests, so they cannot trigger work.
REPLY_TYPES = {PONG, CHAT_REPLY, CAPABILITIES, TASK_UPDATE, TASK_RESULT, TASK_STATE_REPLY, APPROVAL_CHALLENGE,
               ERROR, MEMORY_CHANGES, CONTROL_ACK}
MAX_SYNC_EVENTS = 500


def allowed(peer_scopes_check, msg_type: str) -> bool:
    """`peer_scopes_check(scope) -> bool` is TrustedPeer.has_scope."""
    if msg_type in REPLY_TYPES:
        return True
    needed = REQUIRED_SCOPES.get(msg_type)
    if needed is None:
        return False  # unknown request types fail closed
    return any(peer_scopes_check(s) for s in needed)


def backoff_delay(attempt: int, base: float = 1.0, cap: float = 60.0) -> float:
    """Full-jitter exponential backoff: uniform(0, min(cap, base * 2^attempt))."""
    return random.uniform(0, min(cap, base * (2 ** min(attempt, 16))))


def parse_address(address: str, default_port: int = DEFAULT_MESH_PORT) -> Optional[tuple]:
    """'host:port' | 'host' | '[v6]:port' -> (host, port); None if unusable."""
    if not address:
        return None
    address = address.strip()
    if address.startswith("["):
        host, _, rest = address[1:].partition("]")
        port = rest.lstrip(":")
    elif address.count(":") == 1:
        host, port = address.split(":")
    else:
        host, port = address, ""
    try:
        return host, int(port) if port else default_port
    except ValueError:
        return None


def ws_url(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"wss://{host}:{port}/mesh"
