"""The one policy engine: decides how risky an action is, from rules in `policy.json`.

Used by every device (through `security.gate`) and by the hub. Nothing here asks a model: the decision depends
only on the tool, its arguments, where the request came from, and the rules.

    SAFE         runs without asking
    CONFIRM      the owner must approve on a screen
    CONFIRM_PIN  the owner must approve and type the PIN
    BLOCKED      never runs

Rules only ever raise the risk of an operation. The single exception is the owner's allow-list (apps and test
commands of listed projects), which makes an exactly matching action SAFE. Unknown tools are BLOCKED.

Pattern rules cannot recognise every harmful command. What they miss is still CONFIRM, with the exact command on
the owner's screen; a shell command is never SAFE unless it is an allow-listed test command.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from shared.constants import RiskLevel

POLICY_FILE = Path(__file__).with_name("policy.json")
LOCAL_FILE_NAME = "policy.local.json"
_ORDER = [RiskLevel.SAFE, RiskLevel.CONFIRM, RiskLevel.CONFIRM_PIN, RiskLevel.BLOCKED]
_PATH_ARGS = ("file_path", "path", "directory_path", "save_path", "target", "project_path", "cwd", "app_or_path")
_CHANGES_FILES = {"file_write", "file_delete", "screen_capture"}
_SHELL_SYNTAX = re.compile(r"[;&|<>$`\\\n\r(){}*?~!#'\"\[\]]")
_TEST_ARG = re.compile(r"-(?:q|v|vv|x)|(?!.*\.\.)[\w][\w./:-]*")


class PolicyError(ValueError):
    """The policy files are unusable. Nothing may run until they are fixed."""


class Origin(str, Enum):
    OWNER = "owner"  # the owner asked for this directly
    UNTRUSTED = "untrusted"  # file, web page, tool output or peer content had a part in this request


def highest(*levels: RiskLevel) -> RiskLevel:
    return max(levels, key=_ORDER.index)


def action_hash(tool: str, arguments: Dict[str, Any], task_id: str) -> str:
    """Identifies exactly one action of one task. Approvals are bound to it."""
    body = json.dumps({"tool": tool, "arguments": arguments, "task_id": task_id}, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class Action:
    tool: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    task_id: str = ""
    origin: Origin = Origin.OWNER
    requester: str = "local"  # device id, "hub" or "local"

    @property
    def hash(self) -> str:
        return action_hash(self.tool, self.arguments, self.task_id)


@dataclass(frozen=True)
class Decision:
    risk: RiskLevel
    reason: str
    rule: str
    operation: str


class PolicyEngine:
    def __init__(self, policy_file: Path = POLICY_FILE, local_file: Optional[Path] = None,
                 protected_dirs: Iterable[Path] = ()):
        try:
            self._raw = json.loads(Path(policy_file).read_text())
            self.version = str(self._raw["version"])
            self.operations = {k: RiskLevel(v) for k, v in self._raw["operations"].items()}
            self.untrusted_minimum = highest(RiskLevel.CONFIRM, RiskLevel(self._raw["untrusted_minimum"]))
            self.tools: Dict[str, str] = dict(self._raw["tools"])
            self.rules = [(r["id"], RiskLevel(r["risk"]), re.compile(r["pattern"], re.IGNORECASE | re.DOTALL),
                           r["reason"]) for r in self._raw["command_rules"]]
            self._secret = [re.compile(p, re.IGNORECASE) for p in self._raw["secret_paths"]]
            self._policy = [re.compile(p) for p in self._raw["policy_paths"]]
            self._system = [re.compile(p) for p in self._raw["system_paths"]]
            unknown = set(self.tools.values()) - set(self.operations)
            if unknown:
                raise ValueError(f"tools use undefined operations: {sorted(unknown)}")
        except (OSError, KeyError, TypeError, ValueError, re.error) as exc:
            raise PolicyError(f"cannot load policy {policy_file}: {exc}") from exc
        self.local_file = Path(local_file) if local_file else None
        self.protected_dirs = [str(Path(p).expanduser().resolve()) for p in protected_dirs]
        self.workspaces: Dict[Path, Path] = {}  # fix worktree -> the project it belongs to (set by Workspaces)
        self.reload()

    # --- owner's local additions ------------------------------------------------------------
    def reload(self) -> None:
        """Owner allow-lists for this device. `raise` may make an operation stricter, never looser."""
        local: Dict[str, Any] = {}
        if self.local_file is not None and self.local_file.exists():
            try:
                local = json.loads(self.local_file.read_text())
                for op, level in (local.get("raise") or {}).items():
                    self.operations[op] = highest(self.operations[op], RiskLevel(level))
            except (OSError, KeyError, AttributeError, ValueError) as exc:
                raise PolicyError(f"cannot load policy {self.local_file}: {exc}") from exc
        self.safe_apps = set(self._raw["safe_apps"]) | set(local.get("safe_apps", []))
        self.test_commands = [c.split() for c in [*self._raw["safe_test_commands"],
                                                  *local.get("safe_test_commands", [])]]
        self.projects = [Path(p).expanduser().resolve() for p in [*self._raw["projects"], *local.get("projects", [])]]

    def allow_project(self, path: str) -> List[str]:
        """Add a project whose tests may run without asking. The caller must have checked the owner's PIN."""
        if self.local_file is None:
            raise PolicyError("this device has no local policy file")
        root = Path(path).expanduser().resolve()
        if not root.is_dir() or root == Path.home().resolve() or root in Path.home().resolve().parents:
            raise PolicyError("choose one project folder, not a parent of your home directory")
        local = json.loads(self.local_file.read_text()) if self.local_file.exists() else {}
        local["projects"] = sorted({*local.get("projects", []), str(root)})
        tmp = self.local_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(local, indent=2))
        os.replace(tmp, self.local_file)
        self.reload()
        return [str(p) for p in self.projects]

    # --- decision -----------------------------------------------------------------------------
    def evaluate(self, tool: str, arguments: Dict[str, Any], origin: Origin = Origin.OWNER,
                 operation: Optional[str] = None) -> Decision:
        """`operation` is for callers that name an operation instead of a registered tool (the hub)."""
        op = self.tools.get(tool) or operation
        if op is None or op not in self.operations:
            return Decision(RiskLevel.BLOCKED, f"'{tool}' is not in the policy", "unknown-tool", op or "unknown")
        if not isinstance(arguments, dict):
            return Decision(RiskLevel.BLOCKED, "arguments must be an object", "bad-arguments", op)
        risk, reason, rule = self.operations[op], f"{op.replace('_', ' ')}", f"operation:{op}"

        raised = [*self._path_rules(op, arguments), *self._command_rules(arguments)]
        if arguments.get("uncommitted"):
            raised.append(("uncommitted-work", RiskLevel.CONFIRM, "the project has uncommitted changes; they would be "
                           "copied to the fix branch"))
        for r_rule, r_risk, r_reason in raised:
            if highest(r_risk, risk) != risk or (r_risk == risk and rule.startswith("operation:")):
                risk, reason, rule = r_risk, r_reason, r_rule

        if not raised and risk == RiskLevel.CONFIRM:
            allowed = self._allow_listed(tool, op, arguments)
            if allowed:
                risk, reason, rule = RiskLevel.SAFE, allowed[1], allowed[0]
        if origin != Origin.OWNER and highest(risk, self.untrusted_minimum) != risk:
            risk, reason, rule = (self.untrusted_minimum,
                                  f"{reason}; requested after reading content you did not write", "untrusted-origin")
        return Decision(risk, reason, rule, op)

    def _is_secret(self, text: str) -> bool:
        return any(p.search(text) for p in self._secret)

    def _in_protected_dir(self, path: str) -> bool:
        return any(path == d or path.startswith(d + os.sep) for d in self.protected_dirs)

    def _path_rules(self, op: str, arguments: Dict[str, Any]) -> List[Tuple[str, RiskLevel, str]]:
        found = []
        for name in _PATH_ARGS:
            value = arguments.get(name)
            if not isinstance(value, str) or not value:
                continue
            real = str(Path(value).expanduser().resolve())  # follows links, so a link cannot hide the target
            if self._is_secret(real) or self._is_secret(value):
                found.append(("secret-path", RiskLevel.BLOCKED, "passwords, keys and tokens are off limits"))
            if self._in_protected_dir(real) or (op in _CHANGES_FILES and any(p.search(real) for p in self._policy)):
                found.append(("policy-path", RiskLevel.BLOCKED, "JARVIS's own keys, policy and audit log are off limits"))
            if op in _CHANGES_FILES and any(p.search(real) for p in self._system):
                found.append(("system-path", RiskLevel.CONFIRM_PIN, "changes system or startup files"))
        return found

    def _command_rules(self, arguments: Dict[str, Any]) -> List[Tuple[str, RiskLevel, str]]:
        command = arguments.get("command")
        if not isinstance(command, str):
            return []
        home = str(Path.home())
        # Also look at the command with quoting removed, so r"m" or \rm is still recognised.
        forms = {re.sub(r"[ \t]+", " ", re.sub(r"\$\{?HOME\}?", "~", text).replace(home, "~"))
                 for text in (command, re.sub(r"['\"\\]", "", command))}
        found = [(rule, risk, reason) for rule, risk, pattern, reason in self.rules
                 if any(pattern.search(f) for f in forms)]
        if any(self._is_secret(f) for f in forms):
            found.append(("secret-path", RiskLevel.BLOCKED, "passwords, keys and tokens are off limits"))
        if any(d in command or d.replace(home, "~") in f for d in self.protected_dirs for f in forms):
            found.append(("policy-path", RiskLevel.BLOCKED, "JARVIS's own keys, policy and audit log are off limits"))
        return found

    def _allow_listed(self, tool: str, op: str, arguments: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        if op == "open_app":
            return ("allowed-app", "allow-listed app") if arguments.get("app_or_path") in self.safe_apps else None
        command, cwd = arguments.get("command"), arguments.get("cwd")
        if tool not in ("run_shell_command", "run_project_command") or not isinstance(command, str) \
                or not isinstance(cwd, str) or _SHELL_SYNTAX.search(command):
            return None
        root = Path(cwd).expanduser().resolve()
        root = self.workspaces.get(root, root)
        if not any(root == p or p in root.parents for p in self.projects):
            return None
        words = shlex.split(command)
        for allowed in self.test_commands:
            if words[:len(allowed)] == allowed and all(_TEST_ARG.fullmatch(w) for w in words[len(allowed):]):
                return "allowed-tests", "tests of an allow-listed project"
        return None


_default: Optional[PolicyEngine] = None


def default_engine() -> PolicyEngine:
    """The shipped rules without any device-specific additions."""
    global _default
    if _default is None:
        _default = PolicyEngine()
    return _default
