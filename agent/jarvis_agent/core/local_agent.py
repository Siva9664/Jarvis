"""
Main Agent Execution Loop for Jarvis.
Orchestrates memory retrieval, ReAct tool dispatching, safety authorization,
and Ollama LLM interactions.
"""

import json
import uuid
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console

# Side-effect imports: importing these modules runs their @register_tool
# decorators, which populate default_registry. Without them the agent has no
# tools (see tests/test_tools.py::test_dev_cli_registry_is_populated).
import agent.jarvis_agent.coding.fixer  # noqa: F401  (registers run_and_fix_project)
import agent.jarvis_agent.tools.gui_tools  # noqa: F401  (registers GUI tools)
import agent.jarvis_agent.tools.system_tools  # noqa: F401  (registers shell/file/memory tools)
from agent.jarvis_agent.core.settings import get_settings
from agent.jarvis_agent.memory.sqlite_memory import SQLiteMemory
from agent.jarvis_agent.tools.registry import default_registry
from backend.app.models.ollama_client import OllamaClient
from shared.safety import SafetyManager

console = Console()

class JarvisAgent:
    def __init__(
        self,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        safety_mode: str = "standard",
        confirmation_hook: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.settings = get_settings()
        self.client = OllamaClient(
            base_url=self.settings.ollama_base_url,
            model=model or self.settings.default_model,
            temperature=self.settings.temperature,
        )
        self.memory = SQLiteMemory()
        self.safety = SafetyManager(mode=safety_mode, confirmation_hook=confirmation_hook)
        self.registry = default_registry

    def _build_system_prompt(self) -> str:
        facts = self.memory.get_all_facts()
        facts_summary = "\n".join([f"- {k}: {v}" for k, v in facts.items()]) if facts else "None recorded yet."

        return f"""You are Jarvis, an intelligent, helpful, and highly capable local personal AI assistant running directly on the user's computer.

CORE PRINCIPLES:
1. Local-First & Privacy: You operate locally on the user's machine.
2. Safe & Reliable: You respect user permissions. Dangerous operations are guarded.
3. Proactive & Autonomous: You can run terminal commands, inspect files, control the computer GUI, and autonomously debug/fix software projects.
4. Memory: You recall past facts and preferences stored about the user.

USER PREFERENCES & FACTS:
{facts_summary}

TOOL CALLING:
When the user asks you to perform an action (e.g. check a file, run a project, open an app, click the screen, remember a fact), use the appropriate tool.
Once tools have finished executing, summarize the result clearly and concisely.
"""

    def handle_message(
        self,
        user_input: str,
        max_tool_turns: int = 10,
        on_status_update: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Processes a user request through the ReAct agent loop.
        """
        # Save user message to persistent SQLite memory
        self.memory.add_message(self.session_id, role="user", content=user_input)

        # Assemble prompt with system prompt and recent history
        past_messages = self.memory.get_messages(self.session_id, limit=20)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()}
        ]
        messages.extend(past_messages)

        tool_schemas = self.registry.get_schemas()

        for turn in range(max_tool_turns):
            if on_status_update:
                on_status_update(f"Thinking (Turn {turn + 1})...")

            # Call Ollama with tools
            response = self.client.chat(messages=messages, tools=tool_schemas)
            message = response.get("message", {})
            content = message.get("content", "")
            tool_calls = message.get("tool_calls", [])

            # If no tool calls, this is the final response
            if not tool_calls:
                self.memory.add_message(self.session_id, role="assistant", content=content)
                return content

            # Append assistant message with tool calls to context
            messages.append(message)
            self.memory.add_message(self.session_id, role="assistant", content=content or "", tool_calls=tool_calls)

            # Process each tool call
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name")
                raw_args = fn.get("arguments", {})

                # Parse arguments if string
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except Exception:
                        args = {}
                else:
                    args = raw_args

                tool_def = self.registry.get_tool(name)
                is_dangerous = tool_def.dangerous if tool_def else False

                if on_status_update:
                    on_status_update(f"Checking safety for tool: {name}...")

                # Safety authorization
                authorized, reason = self.safety.authorize(name, args, is_dangerous_flag=is_dangerous)

                if not authorized:
                    result_output = f"Execution rejected by safety guardrail: {reason}"
                    if on_status_update:
                        on_status_update(f"Action declined: {name}")
                else:
                    if on_status_update:
                        on_status_update(f"Executing: {name}...")
                    result_output = self.registry.execute(name, args)

                # Format tool response
                tool_msg = {
                    "role": "tool",
                    "content": json.dumps(result_output) if not isinstance(result_output, str) else result_output,
                }
                messages.append(tool_msg)
                self.memory.add_message(self.session_id, role="tool", content=tool_msg["content"])

        return "Reached maximum tool execution turns without completing the request."
