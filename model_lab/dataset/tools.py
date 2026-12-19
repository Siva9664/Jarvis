"""The JARVIS tool catalog a trained model is expected to call.

Local device tools mirror `agent.jarvis_agent.tools` (names and required
arguments are checked against the live registry by a test). Mesh and home
tools are the cross-device actions of the hero demo, executed by the mesh
(`mesh.PeerNode.delegate`) and the home-control integration.
"""

from __future__ import annotations

from typing import Any, Dict, List


def _fn(name: str, description: str, props: Dict[str, Dict[str, Any]], required: List[str]) -> Dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required},
    }}


S = {"type": "string"}
I = {"type": "integer"}  # noqa: E741 - schema shorthand

CATALOG: Dict[str, Dict[str, Any]] = {t["function"]["name"]: t for t in [
    # --- local device tools (agent registry) ---
    _fn("run_shell_command", "Run a shell command on this device (needs approval).",
        {"command": S, "cwd": S, "timeout": I}, ["command"]),
    _fn("read_file", "Read a text file.", {"file_path": S, "max_lines": I}, ["file_path"]),
    _fn("write_file", "Write a text file (needs approval).", {"file_path": S, "content": S}, ["file_path", "content"]),
    _fn("list_directory", "List a directory.", {"directory_path": S}, []),
    _fn("open_application", "Open an application or file.", {"app_or_path": S}, ["app_or_path"]),
    _fn("take_screenshot", "Take a screenshot.", {"save_path": S}, []),
    _fn("remember_fact", "Store a fact about the user in personal memory.",
        {"key": S, "value": S, "category": S}, ["key", "value"]),
    _fn("recall_facts", "Search personal memory.", {"query": S}, []),
    _fn("run_and_fix_project", "Run a project and automatically fix errors.",
        {"project_path": S, "command": S, "max_iterations": I}, ["project_path"]),
    # --- mesh tools (peer-to-peer, no hub) ---
    _fn("list_devices", "List the user's paired devices with status and capabilities.", {}, []),
    _fn("delegate_task", "Run a tool on another paired device.",
        {"device": S, "tool": S, "arguments": {"type": "object"}}, ["device", "tool", "arguments"]),
    _fn("send_file", "Send a file from one device to another.",
        {"from_device": S, "path": S, "to_device": S}, ["from_device", "path", "to_device"]),
    _fn("ask_device", "Ask another device's local model a question.", {"device": S, "question": S},
        ["device", "question"]),
    _fn("emergency_stop", "Stop all running tasks on every device.", {}, []),
    # --- home control ---
    _fn("home_control", "Control a smart-home device.",
        {"entity": S, "action": {"type": "string", "enum": ["turn_on", "turn_off", "toggle", "set"]},
         "value": S}, ["entity", "action"]),
    # --- knowledge ---
    _fn("search_knowledge", "Search the user's documents and notes (retrieval).", {"query": S, "limit": I},
        ["query"]),
    _fn("web_search", "Search the web (only when online and allowed).", {"query": S}, ["query"]),
]}


def schemas(names: List[str]) -> List[Dict[str, Any]]:
    return [CATALOG[n] for n in names]


def validate_call(name: str, arguments: Any) -> List[str]:
    """Problems with a tool call against the catalog (empty list = valid)."""
    tool = CATALOG.get(name)
    if tool is None:
        return [f"unknown tool {name!r}"]
    if not isinstance(arguments, dict):
        return ["arguments must be an object"]
    params = tool["function"]["parameters"]
    problems = [f"missing required argument {r!r}" for r in params["required"] if r not in arguments]
    for key, value in arguments.items():
        spec = params["properties"].get(key)
        if spec is None:
            problems.append(f"unexpected argument {key!r}")
            continue
        expected = spec.get("type")
        ok = {"string": isinstance(value, str), "integer": isinstance(value, int) and not isinstance(value, bool),
              "object": isinstance(value, dict), "number": isinstance(value, (int, float))}.get(expected, True)
        if not ok:
            problems.append(f"argument {key!r} should be {expected}")
        if "enum" in spec and value not in spec["enum"]:
            problems.append(f"argument {key!r} must be one of {spec['enum']}")
    return problems
