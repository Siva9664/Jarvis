"""
System & OS Control Tools for Jarvis.
Enables command execution, app launching, file manipulation, and memory management.
"""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.jarvis_agent.coding.process import run_command
from agent.jarvis_agent.memory.personal import get_personal_memory
from agent.jarvis_agent.memory.sqlite_memory import SQLiteMemory
from agent.jarvis_agent.tools.registry import register_tool

memory = SQLiteMemory()

@register_tool(
    name="run_shell_command",
    description="Run a terminal shell command on the host computer and return stdout, stderr, and returncode. Use for running scripts, git commands, system checks, or building projects.",
    dangerous=True,
    confirm_prompt="Run terminal command",
)
def run_shell_command(command: str, timeout: int = 60, cwd: Optional[str] = None) -> Dict[str, Any]:
    """
    Executes a shell command.
    """
    try:
        exit_code, stdout, stderr = run_command(command, cwd or os.getcwd(), timeout)
        return {"stdout": stdout.strip(), "stderr": stderr.strip(), "exit_code": exit_code, "success": exit_code == 0}
    except subprocess.TimeoutExpired:
        return {"error": f"Command timed out after {timeout} seconds", "exit_code": -1, "success": False}
    except Exception as e:
        return {"error": str(e), "exit_code": -1, "success": False}


@register_tool(
    name="system_status",
    description="Current CPU, memory, battery and temperature of this computer.",
    dangerous=False,
)
def system_status() -> Dict[str, Any]:
    import psutil

    from intelligence.hardware import detect

    hw = detect()
    return {"cpu_percent": psutil.cpu_percent(interval=0.2), "ram_available_mb": hw.ram_available_mb,
            "ram_total_mb": hw.ram_total_mb, "battery_percent": hw.battery_percent, "on_ac_power": hw.on_ac_power,
            "max_temp_c": hw.max_temp_c, "disk_free_gb": hw.disk_free_gb}


def launch(app_or_path: str) -> Dict[str, Any]:
    """Start an app and look whether it really runs. `verified` is False when that could not be seen."""
    if app_or_path.startswith("-"):
        return {"success": False, "verified": False, "message": "That is an option, not an app."}
    program = shutil.which(app_or_path)
    try:
        proc = subprocess.Popen([program] if program else ["xdg-open", app_or_path], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            code = proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            code = None
    except OSError as e:
        return {"success": False, "verified": False, "message": f"Failed to open {app_or_path}: {e}"}
    if code:
        return {"success": False, "verified": True, "exit_code": code,
                "message": f"Failed to open {app_or_path} (exit code {code})."}
    if program and code is None:
        return {"success": True, "verified": True, "message": f"{app_or_path} is running."}
    # Ended normally at once: it handed over to a running copy or to the desktop, which cannot be checked.
    return {"success": True, "verified": False, "message": f"Asked the system to open {app_or_path}."}


@register_tool(
    name="open_application",
    description="Open an application on the user's computer (e.g. 'code', 'firefox', 'vlc', or any file/url with system default handler).",
    dangerous=False,
)
def open_application(app_or_path: str) -> str:
    """
    Opens an application or URL using xdg-open on Linux or direct binary.
    """
    return launch(app_or_path)["message"]


@register_tool(
    name="read_file",
    description="Read the text content of a file from the filesystem.",
    dangerous=False,
)
def read_file(file_path: str, max_lines: int = 500) -> str:
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return f"Error: File '{file_path}' does not exist."
    if not path.is_file():
        return f"Error: '{file_path}' is not a file."

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline() for _ in range(max_lines)]
            content = "".join(lines)
            return content
    except Exception as e:
        return f"Error reading file '{file_path}': {str(e)}"


@register_tool(
    name="write_file",
    description="Write content to a file. Overwrites the file if it already exists, and creates parent directories if needed.",
    dangerous=True,
    confirm_prompt="Write/modify file",
)
def write_file(file_path: str, content: str) -> str:
    path = Path(file_path).expanduser().resolve()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to {file_path}"
    except Exception as e:
        return f"Error writing file '{file_path}': {str(e)}"


@register_tool(
    name="list_directory",
    description="List contents of a directory (files and subdirectories).",
    dangerous=False,
)
def list_directory(directory_path: str = ".") -> List[Dict[str, Any]]:
    path = Path(directory_path).expanduser().resolve()
    if not path.exists():
        return [{"error": f"Directory '{directory_path}' does not exist."}]
    if not path.is_dir():
        return [{"error": f"'{directory_path}' is not a directory."}]

    results = []
    try:
        for entry in sorted(path.iterdir()):
            results.append({
                "name": entry.name,
                "is_dir": entry.is_dir(),
                "size_bytes": entry.stat().st_size if entry.is_file() else None,
            })
    except Exception as e:
        results.append({"error": str(e)})
    return results


@register_tool(
    name="remember_fact",
    description="Store an important fact, user preference, or project rule into long-term memory.",
    dangerous=False,
)
def remember_fact(key: str, value: str, category: str = "general") -> str:
    memory.set_fact(key=key, value=value, category=category)
    # Also index it for semantic retrieval; a known key is treated as a correction.
    kind = "preference" if category.startswith("pref") else "semantic"
    get_personal_memory().add(f"{key}: {value}", kind=kind, source="user", key=f"fact.{key}",
                              provenance={"tool": "remember_fact", "category": category})
    return f"Saved to long-term memory: [{category}] {key} -> {value}"


@register_tool(
    name="recall_facts",
    description="Search long-term memory for previously remembered facts or user preferences.",
    dangerous=False,
)
def recall_facts(query: str = "") -> Dict[str, Any]:
    if not query:
        return {"all_facts": memory.get_all_facts()}
    matches = memory.search_facts(query)
    related = [{"content": h.content, "kind": h.kind, "score": round(h.score, 4)}
               for h in get_personal_memory().search(query, limit=5)]
    return {"matches": matches, "related_memories": related}
