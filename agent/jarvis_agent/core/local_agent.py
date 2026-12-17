"""
Local JARVIS agent (dev CLI, voice loop, standalone node).

A thin binding of `intelligence.core.IntelligenceEngine` to this device:
local tools from the tool registry, the shared SafetyManager as the
authorisation hook, the agent's SQLite conversation history and the device's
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
from shared.safety import SafetyManager


class RegistryTools:
    """Adapts the agent ToolRegistry to the engine's ToolExecutor protocol."""

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def schemas(self) -> List[Dict[str, Any]]:
        return self.registry.get_schemas()

    def execute(self, name: str, arguments: Dict[str, Any]) -> Any:
        return self.registry.execute(name, arguments)


class JarvisAgent:
    def __init__(
        self,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        safety_mode: str = "standard",
        confirmation_hook: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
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
        self.safety = SafetyManager(mode=safety_mode, confirmation_hook=confirmation_hook)
        self.registry = default_registry
        self._cancel: Optional[CancelToken] = None
        self.engine = IntelligenceEngine(
            router=self.router,
            history=self.memory,
            memory=memory if memory is not None else get_personal_memory(),
            tools=RegistryTools(self.registry),
            authorize=self._authorize,
            device_context=f"{platform.system()} {platform.machine()}, user files and apps on this device",
            limits=EngineLimits(max_turns=8),
            generation_options={"temperature": self.settings.temperature},
        )

    def _authorize(self, name: str, args: Dict[str, Any]) -> Tuple[bool, str]:
        tool = self.registry.get_tool(name)
        return self.safety.authorize(name, args, is_dangerous_flag=tool.dangerous if tool else True)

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
