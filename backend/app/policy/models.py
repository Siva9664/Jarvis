"""Policy models and enums for Balanced Autonomy"""

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

from shared.constants import RiskLevel

__all__ = ["RiskLevel"]  # re-exported: the policy engine uses the shared scale

class BaseOperation(BaseModel):
    """Base class for all operation schemas"""
    operation: str = Field(..., description="Operation identifier, e.g. 'read_info', 'install_package'")
    device_id: str = Field(..., description="Target device identifier")
    user_id: str = Field(..., description="Requesting user identifier")
    # additional fields specific to operation will be defined in subclasses

# Example operation schemas – can be extended as needed
class ReadInfoOperation(BaseOperation):
    operation: Literal["read_info"] = "read_info"
    # no extra fields needed

class InstallPackageOperation(BaseOperation):
    operation: Literal["install_package"] = "install_package"
    package_name: str = Field(..., description="Name of the package to install")
    version: Optional[str] = Field(None, description="Specific version, if any")

class DiskFormatOperation(BaseOperation):
    operation: Literal["disk_format"] = "disk_format"
    device_path: str = Field(..., description="Path to the device to format, e.g. /dev/sda")
    filesystem: str = Field(..., description="Filesystem type, e.g. ext4")

class AgentActionOperation(BaseOperation):
    """An action an agent wants to run (shell, file, project, GUI, admin).

    The agent's raw tool arguments are kept under `arguments` so the operation
    hash binds the approval to exactly what will run.
    """
    action_type: Optional[str] = Field(None, description="shared.constants.ActionType value")
    tool_name: Optional[str] = Field(None, description="Agent tool that will run")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Raw tool arguments")


class ShellCommandOperation(AgentActionOperation):
    operation: Literal["shell_command"] = "shell_command"

class FileReadOperation(AgentActionOperation):
    operation: Literal["file_read"] = "file_read"

class FileWriteOperation(AgentActionOperation):
    operation: Literal["file_write"] = "file_write"

class FileDeleteOperation(AgentActionOperation):
    operation: Literal["file_delete"] = "file_delete"

class ProjectRunOperation(AgentActionOperation):
    operation: Literal["project_run"] = "project_run"

class GuiActionOperation(AgentActionOperation):
    operation: Literal["gui_action"] = "gui_action"

class AdminOperation(AgentActionOperation):
    operation: Literal["admin_op"] = "admin_op"

class HomeLockOperation(AgentActionOperation):
    operation: Literal["home_lock"] = "home_lock"

class HomeCameraOperation(AgentActionOperation):
    operation: Literal["home_camera"] = "home_camera"

# Mapping of operation name to model class – used by the engine to validate payloads
OPERATION_MODEL_MAP: Dict[str, Any] = {
    "read_info": ReadInfoOperation,
    "install_package": InstallPackageOperation,
    "disk_format": DiskFormatOperation,
    "shell_command": ShellCommandOperation,
    "file_read": FileReadOperation,
    "file_write": FileWriteOperation,
    "file_delete": FileDeleteOperation,
    "project_run": ProjectRunOperation,
    "gui_action": GuiActionOperation,
    "admin_op": AdminOperation,
    "home_lock": HomeLockOperation,
    "home_camera": HomeCameraOperation,
}

class PolicyDecision(BaseModel):
    allow: bool = Field(..., description="Whether the operation may proceed automatically")
    requires_approval: bool = Field(..., description="Whether user approval is required")
    requires_pin: bool = Field(False, description="Whether the approval must also pass a PIN check")
    risk_level: RiskLevel = Field(..., description="Risk classification of the operation")
    policy_version: str = Field(..., description="Version of the policy that produced this decision")
    operation_hash: str = Field(..., description="Hash of the operation payload for approval binding")
