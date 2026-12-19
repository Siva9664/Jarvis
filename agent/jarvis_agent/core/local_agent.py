"""
Local JARVIS agent (dev CLI, voice loop, standalone node).

A thin binding of `intelligence.core.IntelligenceEngine` to this device:
local tools from the tool registry, the policy gate in front of them, the agent's SQLite conversation history and the device's
personal hybrid memory. Runs fully offline with any local model; no hub needed.
"""

import platform
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

# Side-effect imports: importing these modules runs their @register_tool
# decorators, which populate default_registry. Without them the agent has no
# tools (see tests/test_tools.py::test_dev_cli_registry_is_populated).
import agent.jarvis_agent.coding.fixer  # noqa: F401  (registers run_and_fix_project)
import agent.jarvis_agent.tools.gui_tools  # noqa: F401  (registers GUI tools)
import agent.jarvis_agent.tools.system_tools  # noqa: F401  (registers shell/file/memory tools)
from agent.jarvis_agent.core.settings import get_settings
from agent.jarvis_agent.memory.personal import get_personal_memory
from agent.jarvis_agent.memory.sqlite_memory import SQLiteMemory
from agent.jarvis_agent.tools.registry import ToolRegistry, default_registry
from intelligence.core import EngineLimits, EngineResult, IntelligenceEngine
from intelligence.inference.base import CancelToken
from intelligence.inference.router import ModelTarget
from security.gate import Ask, Grant, PolicyDenied, PolicyGate
from security.policy import Action, Origin


class GatedTools:
    """The registry's tools for the engine. `authorize` gets a single-use grant from the policy gate and
    `execute` spends it, so a call the gate did not approve cannot run."""

    def __init__(self, registry: ToolRegistry, gate: PolicyGate, ask: Optional[Ask] = None,
                 always_ask: bool = False):
        self.registry = registry
        self.gate = gate
        self.ask = ask
        self.always_ask = always_ask
        self._grants: Dict[str, Grant] = {}

    def authorize(self, name: str, arguments: Dict[str, Any], origin: Origin = Origin.UNTRUSTED) -> Tuple[bool, str]:
        action = Action(name, arguments, origin=Origin.UNTRUSTED if self.always_ask else origin)
        try:
            self._grants[action.hash] = self.gate.authorize(action, self.ask)
        except PolicyDenied as exc:
            return False, str(exc)
        return True, "approved"

    def schemas(self) -> List[Dict[str, Any]]:
        return self.registry.get_schemas()

    def execute(self, name: str, arguments: Dict[str, Any]) -> Any:
        grant = self._grants.pop(Action(name, arguments).hash, None)
        perform = self.gate.performer(grant, lambda a: self.gate.authorize(a, self.ask)) if grant else None
        return self.registry.execute(name, arguments, grant, perform)


class JarvisAgent:
    def __init__(
        self,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        safety_mode: str = "standard",
        ask: Optional[Ask] = None,
        gate: Optional[PolicyGate] = None,
        router=None,
        memory=None,
        history=None,
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.settings = get_settings()
        if router is None:
            # The same runtime every JARVIS process uses: registry model, hardware-aware
            # selection, smaller fallbacks, offline-capable backends.
            from intelligence.runtime import get_device_runtime

            router = get_device_runtime(self.settings.data_dir, ollama_url=self.settings.ollama_base_url).router
        self.router = router
        if model:
            self.router.set_route("chat", [ModelTarget("ollama", model)] + self.router.routes.get("chat", []))
            self.router.set_route("tools", self.router.routes["chat"])
        self.memory = history or SQLiteMemory()
        self.safety_mode = safety_mode
        self.gate = gate or PolicyGate()
        self.registry = default_registry
        self.tools = GatedTools(self.registry, self.gate, ask, always_ask=safety_mode == "strict")
        self._cancel: Optional[CancelToken] = None
        self.engine = IntelligenceEngine(
            router=self.router,
            history=self.memory,
            memory=memory if memory is not None else get_personal_memory(),
            tools=self.tools,
            authorize=self.tools.authorize,
            device_context=f"{platform.system()} {platform.machine()}, user files and apps on this device",
            limits=EngineLimits(max_turns=8),
            generation_options={"temperature": self.settings.temperature},
        )

    def cancel(self) -> None:
        """Stop the request in progress (emergency stop / user pressed stop)."""
        if self._cancel is not None:
            self._cancel.cancel()

    def respond(self, user_input: str, on_status_update: Optional[Callable[[str], None]] = None) -> EngineResult:
        self._cancel = CancelToken()
        try:
            return self.engine.respond(self.session_id, user_input, cancel=self._cancel, on_event=on_status_update)
        finally:
            self._cancel = None

    def handle_message(
        self,
        user_input: str,
        max_tool_turns: int = 8,
        on_status_update: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Backwards-compatible entry point used by main.py: returns the reply text."""
        self.engine.limits.max_turns = max_tool_turns
        return self.respond(user_input, on_status_update).content
