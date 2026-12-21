"""
JARVIS Shared Network Protocols and Schema Definitions.
Used across Central Brain, Distributed Agents, Dashboard, and Android app.
"""

import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from shared.constants import APPROVAL_TTL_SECONDS, ActionType, RiskLevel, TaskStatus


# --- Device Registration & Telemetry ---
def registration_message(device_id: str, signed_at: float) -> bytes:
    """Bytes a device signs with its Ed25519 key to prove key possession at registration."""
    return f"jarvis-register|{device_id}|{signed_at:.3f}".encode()


class DeviceRegistrationRequest(BaseModel):
    device_id: str
    name: str
    os_name: str
    os_version: str
    arch: str
    ip_address: str
    cpu_cores: int
    ram_total_mb: int
    has_gpu: bool = False
    gpu_name: Optional[str] = None
    disk_free_gb: float
    capabilities: List[str] = Field(default_factory=list)
    cluster_secret: str
    # Proof of key possession (security.identity). Optional for legacy agents;
    # once a device id is bound to a key, it is required.
    public_key: Optional[str] = None
    signature: Optional[str] = None
    signed_at: Optional[float] = None

class DeviceRegistrationResponse(BaseModel):
    success: bool
    device_id: str
    auth_token: str
    message: str
    hub: Optional[Dict[str, str]] = None  # the hub's public identity; devices remember it and check its signatures

class DeviceMetrics(BaseModel):
    cpu_percent: float
    ram_used_mb: int
    gpu_util_percent: Optional[float] = None
    disk_free_gb: float
    active_workloads: int = 0

class DeviceHeartbeat(BaseModel):
    device_id: str
    timestamp: float
    metrics: DeviceMetrics

# --- Task Execution & State ---
class TaskCreateRequest(BaseModel):
    title: str
    description: Optional[str] = None
    target_device_id: Optional[str] = None
    required_capabilities: List[str] = Field(default_factory=list)
    requires_gpu: bool = False
    project_path: Optional[str] = None
    command: Optional[str] = None
    session_id: Optional[str] = None

class TaskDispatchMessage(BaseModel):
    task_id: str
    action_type: ActionType
    tool_name: str
    arguments: Dict[str, Any]
    execution_token: str
    timeout_seconds: int = 300

class TaskOutputStream(BaseModel):
    task_id: str
    stream: str # "stdout" or "stderr"
    content: str
    sequence: int

class TaskStatusUpdate(BaseModel):
    task_id: str
    status: TaskStatus
    device_id: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

# --- Approvals ---
class ApprovalChallenge(BaseModel):
    approval_id: str
    task_id: str
    device_id: str
    action_type: ActionType
    description: str
    payload: Dict[str, Any]
    diff: Optional[str] = None
    expires_in_seconds: int = APPROVAL_TTL_SECONDS

class ApprovalRequest(BaseModel):
    """A device asks the owner's devices to approve exactly one action."""
    approval_id: str = Field(min_length=1, max_length=128)
    task_id: str
    tool_name: str
    payload: Dict[str, Any]  # the tool arguments, shown in full on the owner's screen
    action_hash: str  # security.policy.action_hash(tool_name, payload, task_id)
    risk_level: RiskLevel
    origin: str = "owner"  # "untrusted" when file, web, tool or peer content led to this request
    description: str = ""
    action_type: Optional[str] = None
    executor: Optional[str] = None
    requester: Optional[str] = None
    expires_at: float
    error: Optional[str] = None  # why an earlier answer was refused, e.g. a wrong PIN


class ApprovalResponse(BaseModel):
    """The owner's answer, signed with the key of the device it was given on.

    The PIN is typed on a screen. It travels only inside the encrypted link, is not part of the signed text and is
    never logged.
    """
    approval_id: str
    task_id: str
    action_hash: str
    approved: bool
    approver: str  # device id
    signature: str = ""
    pin: Optional[str] = Field(default=None, repr=False)

    def signing_bytes(self) -> bytes:
        return "|".join(["jarvis-approval-v1", self.approval_id, self.task_id, self.action_hash,
                         "yes" if self.approved else "no", self.approver]).encode()


# --- Tasks between devices (mesh) ---
SCHEMA_VERSION = 1
MAX_TASK_LIFETIME_SECONDS = 7 * 86400  # a device remembers finished task ids at least this long


class WireMessage(BaseModel):
    """Versioned message between devices. Unknown versions and unknown fields are refused."""
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = SCHEMA_VERSION


class TaskStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(min_length=1, max_length=64)
    arguments: Dict[str, Any] = Field(default_factory=dict)


class TaskRequest(WireMessage):
    """One device asks another to do something. The only message that can start work there, and only after the
    policy gate on that device allowed every step."""
    task_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    source_device: str
    target_device: str
    task_type: str = Field(default="command", max_length=64)
    project: Optional[str] = Field(default=None, max_length=200)  # a project name known to the target
    steps: List[TaskStep] = Field(min_length=1, max_length=20)
    permissions: List[str]  # policy operations this task may use; a step that needs another one is refused
    timeout_seconds: int = Field(default=600, ge=1, le=3600)  # per step
    created_at: float
    expires_at: float  # not started after this
    origin: Literal["owner", "untrusted"] = "owner"
    signature: str = ""

    def signing_bytes(self) -> bytes:
        body = self.model_dump(mode="json", exclude={"signature"})
        return b"jarvis-task|" + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class TaskUpdate(WireMessage):
    task_id: str
    stream: Literal["stdout", "stderr"] = "stdout"
    content: str = ""


class TaskResult(WireMessage):
    task_id: str
    success: bool
    result: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    device_id: str


class TaskState(WireMessage):
    """What a device knows about a task it was given. The sender of the task asks after losing contact."""
    task_id: str
    state: Literal["running", "accepted", "executing", "completed", "unknown"]  # executing: cut off in the middle
    completion: Optional[Dict[str, Any]] = None  # the stored TaskResult fields
    app_running: bool = False  # it started a program that still runs
    known_for: float = 0.0  # seconds for which its record of tasks is complete


class CapabilityAdvert(BaseModel):
    """What a device can do right now. Sent on connect and every minute to devices that may see its status."""
    model_config = ConfigDict(extra="ignore")
    schema_version: Literal[1] = SCHEMA_VERSION
    device_id: str
    name: str = ""
    os: str = ""
    os_name: str = ""  # as people call it: "Ubuntu 24.04"
    cpu: Dict[str, Any] = Field(default_factory=dict)  # arch, cores, percent
    ram: Dict[str, Any] = Field(default_factory=dict)  # total_mb, available_mb
    gpu: Optional[Dict[str, Any]] = None  # memory_mb
    battery: Optional[Dict[str, Any]] = None  # percent, on_ac_power
    available_models: List[str] = Field(default_factory=list)
    model_stats: Dict[str, Dict[str, Any]] = Field(default_factory=dict)  # ram_mb, tokens_per_second, idle_seconds, tasks
    projects: List[str] = Field(default_factory=list)  # names only, never paths
    tools: List[str] = Field(default_factory=list)
    online_status: Literal["online", "offline", "stopped"] = "online"
    sent_at: float = 0.0


class ApprovalResolution(BaseModel):
    approval_id: Optional[str] = None  # the URL path is authoritative
    approved: bool
    reason: Optional[str] = None
    pin: Optional[str] = None  # required to approve CONFIRM_PIN actions


class ClientTokenRequest(BaseModel):
    cluster_secret: str
    client_name: str = Field(default="dashboard", min_length=1, max_length=64)

# --- Chat & Interaction ---
class ChatMessage(BaseModel):
    role: str # "user", "assistant", "system", "tool"
    content: str
    device_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    preferred_device_id: Optional[str] = None
