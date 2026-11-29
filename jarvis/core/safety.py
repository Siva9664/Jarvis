"""
Safety Guardrails and Interactive Confirmation System for Jarvis.
Ensures destructive operations (terminal commands, file writes/deletions, GUI automation)
are vetted or require explicit user confirmation.
"""

import re
from typing import Any, Callable, Dict, Optional, Tuple
from enum import Enum
from rich.prompt import Confirm
from rich.console import Console

console = Console()

class RiskLevel(Enum):
    SAFE = "safe"
    CONFIRMATION_REQUIRED = "confirmation_required"
    BLOCKED = "blocked"

# Highly dangerous patterns that should be outright blocked or strictly confirmed
BLOCKED_PATTERNS = [
    r"rm\s+-rf\s+(/\s*$|/\*|~\s*$|~\*)",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",  # fork bomb
    r">\s*/dev/sd[a-z]",
    r"mkfs",
    r"dd\s+if=.*of=/dev/sd",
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

class SafetyManager:
    def __init__(self, mode: str = "standard", confirmation_hook: Optional[Callable[[str, Dict[str, Any]], bool]] = None):
        self.mode = mode
        # Optional custom confirmation hook (e.g., for GUI or voice confirmation)
        self.confirmation_hook = confirmation_hook or self._default_cli_confirm

    def _default_cli_confirm(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        console.print(f"\n[bold yellow]⚠️  SAFETY CONFIRMATION REQUIRED[/bold yellow]")
        console.print(f"Tool: [bold cyan]{tool_name}[/bold cyan]")
        console.print("Arguments:")
        for k, v in arguments.items():
            str_v = str(v)
            if len(str_v) > 200:
                str_v = str_v[:200] + "... [truncated]"
            console.print(f"  • [bold]{k}[/bold]: {str_v}")
        
        return Confirm.ask("[bold red]Do you want Jarvis to proceed with this action?[/bold red]", default=False)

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
                return RiskLevel.CONFIRMATION_REQUIRED, f"Executing system shell command: '{cmd}'"

            # Check for file modification / removal commands
            if any(term in cmd.split() for term in ["rm", "sudo", "mv", "chmod", "chown", "curl", "wget"]):
                return RiskLevel.CONFIRMATION_REQUIRED, f"Shell command involves potential modification: '{cmd}'"

        # Check file operations on sensitive paths
        if tool_name in ("write_file", "delete_file", "run_shell_command"):
            for path_arg in ("path", "file_path", "target"):
                val = str(arguments.get(path_arg, ""))
                for sens in SENSITIVE_PATHS:
                    if sens in val:
                        return RiskLevel.CONFIRMATION_REQUIRED, f"Operation accesses sensitive system path: {val}"

        # If tool itself is flagged as dangerous
        if is_dangerous_flag:
            return RiskLevel.CONFIRMATION_REQUIRED, f"Tool '{tool_name}' is marked as high-impact."

        return RiskLevel.SAFE, "Safe action."

    def authorize(self, tool_name: str, arguments: Dict[str, Any], is_dangerous_flag: bool = False) -> Tuple[bool, str]:
        """Evaluates and either permits, confirms, or denies execution."""
        risk, reason = self.evaluate(tool_name, arguments, is_dangerous_flag)
        
        if risk == RiskLevel.BLOCKED:
            return False, f"Action blocked for safety reasons: {reason}"
        
        if risk == RiskLevel.CONFIRMATION_REQUIRED:
            confirmed = self.confirmation_hook(tool_name, arguments)
            if confirmed:
                return True, "User confirmed action."
            else:
                return False, "User declined the confirmation request."
                
        return True, "Action is pre-authorized as safe."
