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
    # Stop requested and sent to the device; waiting for the device to confirm ("Stopping").
    CANCELLING = "CANCELLING"
    # Stop requested but the device has not confirmed that execution ended ("Stop unconfirmed").
    CANCEL_UNCONFIRMED = "CANCEL_UNCONFIRMED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    # Only set once the device confirms nothing is executing, or the task never reached a device ("Stopped").
    CANCELLED = "CANCELLED"


TERMINAL_TASK_STATUSES = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})


class CancelOutcome(str, Enum):
    """What a device reports after it was asked to stop a task (`task.cancel_ack`)."""
    STOPPED = "STOPPED"                    # work was running or waiting; it has ended and been verified
    ALREADY_FINISHED = "ALREADY_FINISHED"  # it finished on its own first; the ack carries the real result
    NOT_RUNNING = "NOT_RUNNING"            # device has no record of the task (e.g. agent restarted)
    CANNOT_INTERRUPT = "CANNOT_INTERRUPT"  # runner cannot be interrupted safely; it will report its real result
    KILL_FAILED = "KILL_FAILED"            # signals sent, but some process is still alive

class DeviceStatus(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    BUSY = "busy"

class ActionType(str, Enum):
    SHELL_COMMAND = "SHELL_COMMAND"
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

class EventType(str, Enum):
    STATUS_CHANGE = "STATUS_CHANGE"
    TOOL_CALL = "TOOL_CALL"
    OUTPUT_STREAM = "OUTPUT_STREAM"
    ERROR = "ERROR"
    VERIFICATION = "VERIFICATION"
    HEARTBEAT = "HEARTBEAT"
