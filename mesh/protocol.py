"""Mesh message types, scope requirements and shared helpers.

Every frame on a mesh link is a `security.envelope` envelope. Before pairing
only `identity.get` (raw JSON) and `pair.request` (signed, plaintext) are
accepted; after pairing every frame is signed *and* encrypted to its
recipient, and its sender must be in the trust store at the moment it arrives.
"""

from __future__ import annotations

import random
from typing import Dict, Optional, Set

from security.scopes import Scope

MESH_VERSION = 1
DEFAULT_MESH_PORT = 47470
DEFAULT_DISCOVERY_PORT = 47474
MAX_FRAME_BYTES = 4 * 2**20
OUTBOX_LIMIT = 500
ESTOP_FUTURE_SKEW_SECONDS = 300.0

# Pre-trust frames
IDENTITY_GET = "identity.get"
IDENTITY = "identity"
PAIR_REQUEST = "pair.request"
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
MEMORY_PULL = "memory.pull"  # ask a peer for its shared memory changes since a timestamp
MEMORY_PUSH = "memory.push"  # offer our shared memory changes to a peer
MEMORY_CHANGES = "memory.changes"  # reply to a pull (records) or a push (merge stats)

# Task dialect shared with the hub client (shared/protocols.py)
TASK_DISPATCH = "task.dispatch"
TASK_CANCEL = "task.cancel"
TASK_OUTPUT = "task.output_stream"
TASK_COMPLETED = "task.completed"
APPROVAL_CHALLENGE = "approval.challenge"
APPROVAL_RESOLVED = "approval.resolved"

# Scopes a peer must hold to *send* each request type. Any of the listed
# scopes is enough (ADMIN always is, via TrustedPeer.has_scope).
REQUIRED_SCOPES: Dict[str, Set[Scope]] = {
    HELLO: {Scope.STATUS, Scope.CHAT, Scope.DELEGATE, Scope.APPROVE},
    PING: {Scope.STATUS, Scope.CHAT, Scope.DELEGATE, Scope.APPROVE},
    CHAT: {Scope.CHAT},
    TASK_DISPATCH: {Scope.DELEGATE},
    TASK_CANCEL: {Scope.DELEGATE, Scope.APPROVE},
    APPROVAL_RESOLVED: {Scope.APPROVE},
    ESTOP: {Scope.APPROVE},
    MEMORY_PULL: {Scope.MEMORY_READ},
    MEMORY_PUSH: {Scope.MEMORY_WRITE},
}

# Replies to requests *we* made: accepted from any trusted peer, but only
# matched against our own outstanding requests, so they cannot trigger work.
REPLY_TYPES = {PONG, CHAT_REPLY, TASK_OUTPUT, TASK_COMPLETED, APPROVAL_CHALLENGE, ERROR, MEMORY_CHANGES}
MAX_SYNC_RECORDS = 500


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
    return f"ws://{host}:{port}/mesh"
