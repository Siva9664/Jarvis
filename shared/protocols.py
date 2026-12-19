"""
JARVIS Shared Network Protocols and Schema Definitions.
Used across Central Brain, Distributed Agents, Dashboard, and Android app.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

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
