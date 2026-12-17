"""
Safety guardrails shared by the hub (brain) and device agents.

Classifies a tool call as SAFE, CONFIRM or BLOCKED (CONFIRM_PIN is treated as CONFIRM). How a
confirmation is obtained is up to the caller (CLI prompt, phone approval card,
...): pass a `confirmation_hook`. Without one, confirmation requests are denied
(fail closed), so a headless process never silently runs a risky action.
"""

import re
from typing import Any, Callable, Dict, Optional, Tuple

from shared.constants import RiskLevel

ConfirmationHook = Callable[[str, Dict[str, Any]], bool]

# Highly dangerous patterns that should be outright blocked or strictly confirmed
BLOCKED_PATTERNS = [
    r"rm\s+-rf\s+(/\s*$|/\*|~\s*$|~\*)",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",  # fork bomb
    r">\s*/dev/sd[a-z]",
    r"mkfs",
    r"dd\s+if=.*of=/dev/sd",
    r"--no-preserve-root",
    # recursive delete of / , ~ or $HOME with flags in any order (rm -fr /, rm -r -f ~/, rm --recursive /*)
    r"\brm\s+(?:-{1,2}[\w-]+\s+)*(?:/|/\*|~/?|~/\*|\$HOME/?|\$HOME/\*)(?:\s|;|&|\||$)",
    # recursive permission / ownership change on the filesystem root
    r"\bch(?:mod|own)\s+(?:-\w+\s+)*-\w*R\w*\s+(?:\S+\s+)?/(?:\s|;|&|$)",
    # download-and-execute: never run a remote script unseen (download it, inspect it, then run it)
    r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|da|k)?sh\b",
]

SENSITIVE_PATHS = [
    "/etc",
    "/boot",
    "/root",
    "~/.ssh",
    "~/.gnupg",
    "~/.bashrc",
    "~/.zshrc",
]

def deny_all(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """Default confirmation hook: refuse anything that needs a human."""
    return False


class SafetyManager:
    def __init__(self, mode: str = "standard", confirmation_hook: Optional[ConfirmationHook] = None):
        self.mode = mode
        self.confirmation_hook: ConfirmationHook = confirmation_hook or deny_all

    def evaluate(self, tool_name: str, arguments: Dict[str, Any], is_dangerous_flag: bool = False) -> Tuple[RiskLevel, str]:
        """Evaluates whether the tool execution is safe, requires confirmation, or is blocked."""
        if self.mode == "permissive":
            return RiskLevel.SAFE, "Permissive mode enabled."

        # Check shell command risk
        if tool_name == "run_shell_command":
            cmd = arguments.get("command", "")
            for pattern in BLOCKED_PATTERNS:
                if re.search(pattern, cmd):
                    return RiskLevel.BLOCKED, f"Command matches blocked critical safety pattern: {pattern}"

            # Any shell execution in strict/standard mode requires review if marked dangerous
            if is_dangerous_flag or self.mode == "strict":
                return RiskLevel.CONFIRM, f"Executing system shell command: '{cmd}'"

            # Check for file modification / removal commands
            if any(term in cmd.split() for term in ["rm", "sudo", "mv", "chmod", "chown", "curl", "wget"]):
                return RiskLevel.CONFIRM, f"Shell command involves potential modification: '{cmd}'"

        # Check file operations on sensitive paths
        if tool_name in ("write_file", "delete_file", "run_shell_command"):
            for path_arg in ("path", "file_path", "target"):
                val = str(arguments.get(path_arg, ""))
                for sens in SENSITIVE_PATHS:
                    if sens in val:
                        return RiskLevel.CONFIRM, f"Operation accesses sensitive system path: {val}"

        # If tool itself is flagged as dangerous
        if is_dangerous_flag:
            return RiskLevel.CONFIRM, f"Tool '{tool_name}' is marked as high-impact."

        return RiskLevel.SAFE, "Safe action."

    def authorize(self, tool_name: str, arguments: Dict[str, Any], is_dangerous_flag: bool = False) -> Tuple[bool, str]:
        """Evaluates and either permits, confirms, or denies execution."""
        risk, reason = self.evaluate(tool_name, arguments, is_dangerous_flag)

        if risk == RiskLevel.BLOCKED:
            return False, f"Action blocked for safety reasons: {reason}"

        if risk in (RiskLevel.CONFIRM, RiskLevel.CONFIRM_PIN):
            confirmed = self.confirmation_hook(tool_name, arguments)
            if confirmed:
                return True, "User confirmed action."
            else:
                return False, "User declined the confirmation request."

        return True, "Action is pre-authorized as safe."
