"""
JARVIS Shared Network Protocols and Schema Definitions.
Used across Central Brain, Distributed Agents, Dashboard, and Android app.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from shared.constants import ActionType, TaskStatus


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
    expires_in_seconds: int = 300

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
