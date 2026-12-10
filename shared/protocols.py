"""
JARVIS Shared Network Protocols and Schema Definitions.
Used across Central Brain, Distributed Agents, Dashboard, and Android app.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from shared.constants import ActionType, CancelOutcome, TaskStatus


# --- Device Registration & Telemetry ---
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

# --- Cancellation (per task) ---
class TaskCancelRequest(BaseModel):
    """Hub -> assigned agent: stop this task. Safe to resend; the agent answers every copy."""
    type: str = "task.cancel"
    task_id: str
    cancel_id: str


class TaskCancelAck(BaseModel):
    """Agent -> hub: the outcome of a stop request. Accepted only from the task's assigned device."""
    type: str = "task.cancel_ack"
    task_id: str
    cancel_id: Optional[str] = None
    outcome: CancelOutcome
    detail: str = ""
    # Processes the agent signalled and verified as exited (empty if nothing was running).
    pids: List[int] = Field(default_factory=list)
    # Set for ALREADY_FINISHED: the task's real result.
    success: Optional[bool] = None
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
    approval_id: str
    approved: bool
    reason: Optional[str] = None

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
