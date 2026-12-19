"""The single gate in front of every action on a device.

    decide()     policy decision, always written to the audit log
    challenge()  opens an approval bound to one task and one exact action (single use, short-lived)
    accept()     checks an answer: signature of a paired device, hash, expiry, PIN
    grant()      issues a single-use Grant, only for a SAFE or approved action
    Grant.use()  the only way to run a tool; refuses other arguments, a second use, or during an emergency stop

Tools refuse to run without a Grant (`ToolRegistry.execute`, `TaskExecutor`, `AutonomousFixer`), so forgetting to
ask is an error instead of a bypass.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple, Union

from security.audit import AuditLog
from security.identity import PublicIdentity, verify_signature
from security.policy import Action, Decision, Origin, PolicyEngine, highest
from shared.constants import APPROVAL_TTL_SECONDS, RiskLevel
from shared.protocols import ApprovalRequest, ApprovalResponse

logger = logging.getLogger("jarvis.gate")

# Asks the person at this device. Returns False / True, or (True, pin) when a PIN was typed.
Ask = Callable[[ApprovalRequest], Union[bool, Tuple[bool, Optional[str]]]]

NOT_ANSWERED = "nobody answered the approval request in time; nothing was run"


class PolicyDenied(PermissionError):
    """The action did not pass the gate and was not run."""


@dataclass
class _Pending:
    action: Action
    decision: Decision
    request: ApprovalRequest
    approver: Optional[str] = None
    approved: Optional[bool] = None


class Grant:
    """Permission to run one action once. Only `PolicyGate` creates these."""

    def __init__(self, gate: "PolicyGate", action: Action, decision: Decision, approver: Optional[str]):
        self.gate, self.action, self.decision, self.approver = gate, action, decision, approver
        self._used = False
        self._reruns = 0
        self._succeeded: Optional[bool] = None
        self._detail: Any = ""

    @contextmanager
    def use(self, tool: str, arguments: Dict[str, Any]) -> Iterator["Grant"]:
        """Run the action inside this block; its result is written to the audit log."""
        self.gate._redeem(self, tool, arguments)
        try:
            yield self
        except BaseException as exc:
            self.gate._audit("result", self.action, self.decision, outcome="failed", approver=self.approver,
                             detail=f"{type(exc).__name__}: {exc}")
            raise
        self.gate._audit("result", self.action, self.decision, approver=self.approver, detail=self._detail,
                         outcome={True: "succeeded", False: "failed", None: "finished"}[self._succeeded])

    def result(self, succeeded: bool, detail: Any = "") -> None:
        self._succeeded, self._detail = succeeded, detail


class PolicyGate:
    def __init__(self, engine: Optional[PolicyEngine] = None, audit: Optional[AuditLog] = None, *, pin_verifier=None,
                 device_id: str = "local", approval_ttl: float = APPROVAL_TTL_SECONDS):
        if audit is None:  # there is always a log; callers can only choose where it is
            audit = AuditLog(Path(os.getenv("JARVIS_DATA_DIR", Path.home() / ".jarvis")) / "audit.db")
        if pin_verifier is None:
            from security.pin import HashedPinVerifier

            pin_verifier = HashedPinVerifier(os.getenv("JARVIS_OWNER_PIN_HASH") or None)
        self.engine = engine or PolicyEngine()
        self.audit = audit
        limiter = getattr(pin_verifier, "limiter", None)
        if limiter is not None and limiter.on_lockout is None:
            limiter.on_lockout = lambda who, seconds: audit.record(
                "lockout", tool="pin", requester=who, outcome=f"too many wrong PINs, locked for {seconds:.0f} s")
        self.pin_verifier = pin_verifier
        self.device_id = device_id
        self.approval_ttl = approval_ttl
        self.stopped = threading.Event()  # emergency stop
        self._pending: Dict[str, _Pending] = {}
        self._lock = threading.Lock()

    def _audit(self, event: str, action: Action, decision: Decision, *, outcome: str, approver: Optional[str] = None,
               detail: Any = "") -> None:
        self.audit.record(event, task_id=action.task_id, action_hash=action.hash, tool=action.tool,
                          operation=decision.operation, risk=decision.risk.value, origin=action.origin.value,
                          requester=action.requester, approver=approver, outcome=outcome, detail=detail)

    # --- decision and approval --------------------------------------------------------------
    def decide(self, action: Action) -> Decision:
        decision = self.engine.evaluate(action.tool, action.arguments, action.origin)
        outcome = {RiskLevel.SAFE: "allowed", RiskLevel.BLOCKED: "blocked"}.get(decision.risk, "approval needed")
        self._audit("request", action, decision, outcome=outcome,
                    detail={"rule": decision.rule, "reason": decision.reason, "arguments": action.arguments})
        return decision

    def challenge(self, action: Action, decision: Decision) -> ApprovalRequest:
        request = ApprovalRequest(
            approval_id=f"appr-{uuid.uuid4().hex}", task_id=action.task_id, tool_name=action.tool,
            payload=action.arguments, action_hash=action.hash, risk_level=decision.risk, origin=action.origin.value,
            description=f"{action.tool} needs your approval: {decision.reason}", executor=self.device_id,
            requester=action.requester, expires_at=time.time() + self.approval_ttl)
        with self._lock:
            self._pending[request.approval_id] = _Pending(action, decision, request)
        return request

    def _answer(self, approval_id: str, task_id: Optional[str], digest: Optional[str], approved: bool, approver: str,
                pin_ok: Callable[[], bool]) -> Tuple[bool, str]:
        """Returns (decided, reason). A wrong PIN leaves the approval open until it expires."""
        with self._lock:
            entry = self._pending.get(approval_id)
            problem = None
            if entry is None or entry.approved is not None:
                return False, "no such open approval (already answered or expired)"
            if time.time() > entry.request.expires_at:
                problem = "expired"
            elif task_id != entry.request.task_id or digest != entry.request.action_hash:
                problem = "the answer is for a different action"
            elif approved and entry.decision.risk == RiskLevel.CONFIRM_PIN and not pin_ok():
                problem = "PIN missing, wrong or locked"
            if problem is None:
                entry.approved, entry.approver = approved, approver
        self._audit("approval", entry.action, entry.decision, approver=approver,
                    outcome=f"refused: {problem}" if problem else ("approved" if approved else "declined"))
        return problem is None, problem or ""

    def accept(self, response: ApprovalResponse, signer: PublicIdentity) -> Tuple[bool, str]:
        """An answer signed by a device or the hub. The caller has checked that this signer may approve."""
        if response.approver != signer.device_id or \
                not verify_signature(signer.signing_key, response.signature, response.signing_bytes()):
            return False, "bad signature"
        return self._answer(response.approval_id, response.task_id, response.action_hash, response.approved,
                            signer.device_id, lambda: self.pin_verifier.verify(signer.device_id, response.pin or ""))

    def close(self, approval_id: str) -> None:
        """Nobody answered in time, or the task ended."""
        with self._lock:
            entry = self._pending.pop(approval_id, None)
        if entry is not None and entry.approved is None:
            self._audit("approval", entry.action, entry.decision, outcome="not given")

    # --- grants -------------------------------------------------------------------------------
    def grant(self, action: Action, decision: Decision, approval_id: Optional[str] = None) -> Grant:
        # Decided again here, so a caller cannot pass in a more lenient decision.
        current = self.engine.evaluate(action.tool, action.arguments, action.origin)
        if current.risk == RiskLevel.BLOCKED:
            raise PolicyDenied(f"Blocked by safety policy: {current.reason}")
        if current.risk == RiskLevel.SAFE:
            return Grant(self, action, current, None)
        with self._lock:
            entry = self._pending.get(approval_id or "")
            usable = entry is not None and entry.approved is True and entry.request.action_hash == action.hash \
                and entry.decision.risk == current.risk and time.time() <= entry.request.expires_at
            if usable:
                del self._pending[approval_id]  # an approval is good for one grant
            unanswered = entry is not None and entry.approved is None and time.time() > entry.request.expires_at - 1
        if unanswered:
            raise PolicyDenied(NOT_ANSWERED)
        if not usable:
            raise PolicyDenied("Declined, rejected by policy, or timed out.")
        return Grant(self, action, current, entry.approver)

    def authorize(self, action: Action, ask: Optional[Ask] = None) -> Grant:
        """For requests made on this device. `ask` shows the request to the person in front of it."""
        decision = self.decide(action)
        if decision.risk == RiskLevel.BLOCKED:
            raise PolicyDenied(f"Blocked by safety policy: {decision.reason}")
        if decision.risk == RiskLevel.SAFE:
            return self.grant(action, decision)
        request = self.challenge(action, decision)
        try:
            answer = ask(request) if ask is not None else False
            approved, pin = answer if isinstance(answer, tuple) else (answer, None)
            ok, problem = self._answer(request.approval_id, request.task_id, request.action_hash, bool(approved),
                                       "this device", lambda: self.pin_verifier.verify("local", pin or ""))
            if not ok:
                raise PolicyDenied(f"Not approved: {problem}")
            return self.grant(action, decision, request.approval_id)
        finally:
            self.close(request.approval_id)

    def rerun(self, parent: Grant, tool: str, arguments: Dict[str, Any]) -> Optional[Grant]:
        """Approving `run_and_fix_project` covers running its one command again after each separately approved patch."""
        args = parent.action.arguments
        folder = Path(str(arguments.get("cwd")))
        folder = self.engine.workspaces.get(folder, folder)  # a fix branch of the approved project
        if tool != "run_project_command" or parent.action.tool != "run_and_fix_project" or not parent._used \
                or arguments.get("command") != args.get("command") \
                or Path(str(args.get("project_path"))).expanduser().resolve() != folder \
                or parent._reruns >= int(args.get("max_iterations") or 3):
            return None
        action = Action(tool, arguments, parent.action.task_id, parent.action.origin, parent.action.requester)
        decision = self.engine.evaluate(tool, arguments, action.origin)
        if highest(decision.risk, parent.decision.risk) != parent.decision.risk:
            return None  # riskier than what was approved: needs its own approval
        parent._reruns += 1
        self._audit("request", action, decision, outcome="covered by the task approval", approver=parent.approver)
        return Grant(self, action, decision, parent.approver)

    def performer(self, parent: Grant, authorize: Callable[[Action], Grant]) -> Callable[..., Any]:
        """`perform(tool, arguments, run)`: runs the steps of a larger tool, each through this gate."""
        def perform(tool: str, arguments: Dict[str, Any], run: Callable[[], Any], untrusted: bool = False) -> Any:
            grant = self.rerun(parent, tool, arguments)
            if grant is None:
                grant = authorize(Action(tool, arguments, parent.action.task_id,
                                         Origin.UNTRUSTED if untrusted else parent.action.origin,
                                         parent.action.requester))
            with grant.use(tool, arguments):
                return run()
        return perform

    def _redeem(self, grant: Grant, tool: str, arguments: Dict[str, Any]) -> None:
        action = grant.action
        with self._lock:
            problem = None
            if self.stopped.is_set():
                problem = "Emergency stop is active on this device."
            elif grant._used:
                problem = "this permission was already used"
            elif Action(tool, arguments, action.task_id).hash != action.hash:
                problem = "this permission is for a different action"
            else:
                grant._used = True
        self._audit("run" if problem is None else "refused", action, grant.decision, approver=grant.approver,
                    outcome=problem or "started")
        if problem:
            raise PolicyDenied(problem)


def require_grant(grant: Any) -> Grant:
    if not isinstance(grant, Grant):
        raise PolicyDenied("this action did not pass the policy gate")
    return grant


def no_gate(tool: str, arguments: Dict[str, Any], run: Callable[[], Any], untrusted: bool = False) -> Any:
    """Default for code that runs steps: refuse until a real gate is supplied."""
    raise PolicyDenied(f"{tool}: no policy gate was supplied")
