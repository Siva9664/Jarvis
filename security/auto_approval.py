"""Automatic approval exists for one purpose: the end-to-end test script, with throwaway nodes.

There is no setting for it. A hub, node or agent whose configuration tries to switch it on does not start, so that
nobody can believe it is on, or turn it on later by adding support for a name that is already in a config file.
CONFIRM_PIN actions are never approved automatically, not even there.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from shared.constants import RiskLevel

E2E_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "e2e_real_model.py"
_NAME = re.compile(r"auto_?(?:approv|confirm|accept)|approve_?(?:all|every|auto)|always_?approve|"
                   r"(?:skip|no|disable|without)_?(?:approv|confirm)|approvals?_?(?:off|disabled)", re.I)
_OFF = {"", "0", "false", "no", "off", "none", "null", "never"}


class AutoApprovalRefused(RuntimeError):
    """Automatic approval is not available here."""


def _settings(value: Any, path: str = "") -> Iterator[str]:
    """Names of settings in a config file that ask for automatic approval."""
    if isinstance(value, dict):
        for key, inner in value.items():
            name = f"{path}{key}"
            if _NAME.search(re.sub(r"[\s-]+", "_", str(key))) and (
                    isinstance(inner, (dict, list)) and inner or str(inner).strip().lower() not in _OFF | {"[]", "{}"}):
                yield name
            yield from _settings(inner, f"{name}.")


def refuse_if_configured(*files: Path) -> None:
    """Raise when the environment or one of these JSON files asks for automatic approval. Called at every start."""
    found = [k for k, v in os.environ.items()
             if k.upper().startswith("JARVIS_") and _NAME.search(k) and v.strip().lower() not in _OFF]
    for file in files:
        try:
            found += [f"{name} in {file}" for name in _settings(json.loads(Path(file).read_text()))]
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            continue  # whoever uses this file reports what is wrong with it
    if found:
        raise AutoApprovalRefused(f"Refusing to start: {', '.join(sorted(found))} asks for automatic approval. "
                                  "Every action has to be approved by the owner. Remove the setting.")


class AutoApprover:
    """Answers the approvals shown on a node. Only for scripts/e2e_real_model.py and nodes in the temp folder."""

    def __init__(self, node: Any):
        started = getattr(sys.modules.get("__main__"), "__file__", None)
        if started is None or Path(started).resolve() != E2E_SCRIPT:
            raise AutoApprovalRefused("only scripts/e2e_real_model.py may approve automatically")
        if Path(tempfile.gettempdir()).resolve() not in Path(node.data_dir).resolve().parents:
            raise AutoApprovalRefused("automatic approval is only for nodes in a temporary folder")
        self.node = node
        self.answered: List[Dict[str, Any]] = []
        node.gate.audit.record("auto_approval", requester="e2e script", outcome="switched on for this test node")

    def answer(self) -> Optional[Dict[str, Any]]:
        """Answer the next open approval, if there is one."""
        for pending in self.node.pending_approvals():
            if pending["approval_id"] not in [a["approval_id"] for a in self.answered]:
                approve = pending.get("risk_level") == RiskLevel.CONFIRM.value
                self.answered.append({**pending, "approved": approve})
                self.node.decide(pending["approval_id"], approve)
                return self.answered[-1]
        return None
