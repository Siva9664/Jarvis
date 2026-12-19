"""SafetyManager: the risk of a tool call, for callers that only need the classification (dataset tools, tests).

The rules live in `security/policy.json` and are applied by `security.policy.PolicyEngine`. Running anything goes
through `security.gate.PolicyGate`; this class grants nothing.
"""

from typing import Any, Callable, Dict, Optional, Tuple

from security.policy import PolicyEngine, default_engine, highest
from shared.constants import RiskLevel

ConfirmationHook = Callable[[str, Dict[str, Any]], bool]


def deny_all(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """Default confirmation hook: refuse anything that needs a human."""
    return False


class SafetyManager:
    """`strict` asks for everything. There is no mode that asks for less than the policy does."""

    def __init__(self, mode: str = "standard", confirmation_hook: Optional[ConfirmationHook] = None,
                 engine: Optional[PolicyEngine] = None):
        if mode not in ("standard", "strict"):
            raise ValueError(f"unknown safety mode '{mode}' (use 'standard' or 'strict')")
        self.mode = mode
        self.confirmation_hook: ConfirmationHook = confirmation_hook or deny_all
        self.engine = engine or default_engine()

    def evaluate(self, tool_name: str, arguments: Dict[str, Any], is_dangerous_flag: bool = False) -> Tuple[RiskLevel, str]:
        decision = self.engine.evaluate(tool_name, arguments)
        risk = decision.risk
        if is_dangerous_flag or self.mode == "strict":
            risk = highest(risk, RiskLevel.CONFIRM)
        return risk, decision.reason

    def authorize(self, tool_name: str, arguments: Dict[str, Any], is_dangerous_flag: bool = False) -> Tuple[bool, str]:
        """Whether the call would be permitted. CONFIRM_PIN needs the gate, which checks the PIN."""
        risk, reason = self.evaluate(tool_name, arguments, is_dangerous_flag)
        if risk == RiskLevel.BLOCKED:
            return False, f"Action blocked for safety reasons: {reason}"
        if risk == RiskLevel.CONFIRM_PIN:
            return False, f"Needs approval with the owner's PIN: {reason}"
        if risk == RiskLevel.CONFIRM:
            return (True, "User confirmed action.") if self.confirmation_hook(tool_name, arguments) \
                else (False, "User declined the confirmation request.")
        return True, "Action is pre-authorized as safe."
