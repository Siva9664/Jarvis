"""
JARVIS Shared Constants & Enums.
"""

from enum import Enum


class TaskStatus(str, Enum):
    CREATED = "CREATED"
    PLANNING = "PLANNING"
    WAITING_FOR_DEVICE = "WAITING_FOR_DEVICE"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

class DeviceStatus(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    BUSY = "busy"

class ActionType(str, Enum):
    SHELL_COMMAND = "SHELL_COMMAND"
    READ_INFO = "READ_INFO"
    FILE_READ = "FILE_READ"
    FILE_WRITE = "FILE_WRITE"
    FILE_DELETE = "FILE_DELETE"
    PROJECT_RUN = "PROJECT_RUN"
    GUI_ACTION = "GUI_ACTION"
    ADMIN_OP = "ADMIN_OP"

class RiskLevel(str, Enum):
    """The one risk scale used by the hub policy engine, agents and UIs."""
    SAFE = "SAFE"                # runs without asking
    CONFIRM = "CONFIRM"          # one approval tap on the phone
    CONFIRM_PIN = "CONFIRM_PIN"  # approval plus the owner's PIN
    BLOCKED = "BLOCKED"          # never runs

class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"

# An approval nobody gave within this time is refused (seconds).
APPROVAL_TTL_SECONDS = 120

class EventType(str, Enum):
    STATUS_CHANGE = "STATUS_CHANGE"
    TOOL_CALL = "TOOL_CALL"
    OUTPUT_STREAM = "OUTPUT_STREAM"
    ERROR = "ERROR"
    VERIFICATION = "VERIFICATION"
    HEARTBEAT = "HEARTBEAT"
