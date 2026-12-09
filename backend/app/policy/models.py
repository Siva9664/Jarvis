"""Policy models and enums for Balanced Autonomy"""

from enum import Enum
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    LEVEL_1 = "LEVEL_1"
    LEVEL_2 = "LEVEL_2"
    LEVEL_3 = "LEVEL_3"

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

# Mapping of operation name to model class – used by the engine to validate payloads
OPERATION_MODEL_MAP: Dict[str, Any] = {
    "read_info": ReadInfoOperation,
    "install_package": InstallPackageOperation,
    "disk_format": DiskFormatOperation,
}

class PolicyDecision(BaseModel):
    allow: bool = Field(..., description="Whether the operation may proceed automatically")
    requires_approval: bool = Field(..., description="Whether user approval is required")
    risk_level: RiskLevel = Field(..., description="Risk classification of the operation")
    policy_version: str = Field(..., description="Version of the policy that produced this decision")
    operation_hash: str = Field(..., description="Hash of the operation payload for approval binding")
