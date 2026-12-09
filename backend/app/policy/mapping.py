"""Map an agent's action (action_type / tool name) to a policy operation payload.

Agents speak in `shared.constants.ActionType` values and tool names; the policy
engine speaks in operation names (see `OPERATION_MODEL_MAP`). This module is the
single translation point between the two.
"""

from typing import Any, Dict, Optional

from shared.constants import ActionType

# Tool name wins over action_type: it is the more specific of the two.
TOOL_OPERATION_MAP: Dict[str, str] = {
    "run_shell_command": "shell_command",
    "run_and_fix_project": "project_run",
    "read_file": "file_read",
    "list_directory": "file_read",
    "write_file": "file_write",
    "delete_file": "file_delete",
}

ACTION_OPERATION_MAP: Dict[str, str] = {
    ActionType.SHELL_COMMAND.value: "shell_command",
    ActionType.FILE_READ.value: "file_read",
    ActionType.FILE_WRITE.value: "file_write",
    ActionType.FILE_DELETE.value: "file_delete",
    ActionType.PROJECT_RUN.value: "project_run",
    ActionType.GUI_ACTION.value: "gui_action",
    ActionType.ADMIN_OP.value: "admin_op",
}


class UnmappedActionError(ValueError):
    """The agent's action_type / tool name has no policy operation."""


def operation_for(action_type: Optional[str], tool_name: Optional[str]) -> str:
    if tool_name and tool_name in TOOL_OPERATION_MAP:
        return TOOL_OPERATION_MAP[tool_name]
    if action_type and action_type in ACTION_OPERATION_MAP:
        return ACTION_OPERATION_MAP[action_type]
    raise UnmappedActionError(
        f"No policy operation for action_type={action_type!r}, tool_name={tool_name!r}"
    )


def build_operation_payload(
    *,
    action_type: Optional[str],
    tool_name: Optional[str],
    arguments: Optional[Dict[str, Any]],
    device_id: str,
    user_id: str,
) -> Dict[str, Any]:
    """Build the payload `policy.engine.evaluate()` expects for an agent action."""
    return {
        "operation": operation_for(action_type, tool_name),
        "device_id": device_id,
        "user_id": user_id,
        "action_type": action_type,
        "tool_name": tool_name,
        "arguments": dict(arguments or {}),
    }
