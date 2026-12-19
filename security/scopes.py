"""Permission scopes granted to a paired peer or client.

A scope says what a peer may ask this node to do. Risk (SAFE / CONFIRM /
CONFIRM_PIN / BLOCKED) is decided separately by the policy engine: a peer
needs the scope *and* the action must pass policy and approval.
"""

from enum import Enum
from typing import Dict, Iterable, Set


class Scope(str, Enum):
    STATUS = "status"  # see device status / capabilities
    CHAT = "chat"  # ask this node's model a question
    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"
    FILES_READ = "files_read"
    FILES_WRITE = "files_write"
    SHELL = "shell"
    SCREEN_INPUT = "screen_input"
    DELEGATE = "delegate"  # send reasoning sub-tasks to this node
    APPROVE = "approve"  # resolve approval challenges (owner devices only)
    ADMIN = "admin"  # pair/revoke devices, change policy


DEFAULT_PEER_SCOPES: Set[Scope] = {Scope.STATUS, Scope.CHAT, Scope.DELEGATE}
OWNER_CLIENT_SCOPES: Set[Scope] = set(Scope)

# Policy operation -> scope the requester must hold.
OPERATION_SCOPE: Dict[str, Scope] = {
    "read_info": Scope.STATUS,
    "file_read": Scope.FILES_READ,
    "file_write": Scope.FILES_WRITE,
    "file_delete": Scope.FILES_WRITE,
    "shell_command": Scope.SHELL,
    "project_run": Scope.SHELL,
    "fix_branch": Scope.SHELL,
    "install_package": Scope.SHELL,
    "gui_action": Scope.SCREEN_INPUT,
    "admin_op": Scope.ADMIN,
    "disk_format": Scope.ADMIN,
}


def parse_scopes(values: Iterable[str]) -> Set[Scope]:
    """Parse scope strings; unknown values raise ValueError (no silent widening)."""
    return {Scope(v) for v in values}


def scope_for_operation(operation: str) -> Scope:
    """Unknown operations need ADMIN (fail closed)."""
    return OPERATION_SCOPE.get(operation, Scope.ADMIN)
