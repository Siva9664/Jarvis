"""
Project runner and error diagnostics detector for Jarvis.
Identifies project type, runs commands/tests, and isolates errors & tracebacks.
"""

import json
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel

from agent.jarvis_agent.coding.process import run_command


class ExecutionResult(BaseModel):
    command: str
    exit_code: int
    stdout: str
    stderr: str
    success: bool
    error_summary: Optional[str] = None

class ProjectRunner:
    def __init__(self, project_path: str):
        self.project_path = Path(project_path).expanduser().resolve()

    def detect_project_type(self) -> Dict[str, Any]:
        """Detects language, framework, and default test/run command."""
        if not self.project_path.exists():
            return {"type": "unknown", "command": None, "error": "Path does not exist"}

        # Python
        if (self.project_path / "pytest.ini").exists() or any(self.project_path.glob("test_*.py")):
            return {"type": "python", "runner": "pytest", "default_command": "python3 -m pytest"}
        if (self.project_path / "pyproject.toml").exists() or (self.project_path / "requirements.txt").exists():
            return {"type": "python", "runner": "unittest", "default_command": "python3 -m unittest discover -s ."}
        if (self.project_path / "main.py").exists():
            return {"type": "python", "runner": "script", "default_command": "python3 main.py"}

        # Node / JavaScript / TypeScript
        if (self.project_path / "package.json").exists():
            return {"type": "node", "runner": "npm", "default_command": "npm test"}

        # Rust
        if (self.project_path / "Cargo.toml").exists():
            return {"type": "rust", "runner": "cargo", "default_command": "cargo test"}

        # Go
        if (self.project_path / "go.mod").exists():
            return {"type": "go", "runner": "go", "default_command": "go test ./..."}

        # Check for any python file
        py_files = list(self.project_path.glob("*.py"))
        if py_files:
            return {"type": "python", "runner": "python", "default_command": f"python3 {py_files[0].name}"}

        return {"type": "generic", "runner": "sh", "default_command": None}

    def command_for(self, purpose: str) -> Optional[str]:
        """The command that tests or starts this project, or None. Never a guess that would do something else."""
        root = self.project_path
        try:
            scripts = json.loads((root / "package.json").read_text()).get("scripts") or {}
        except (OSError, ValueError, AttributeError):
            scripts = {}
        if purpose == "test":
            if any(root.glob("tests/test_*.py")) and not any(root.glob("test_*.py")):
                return "python3 -m pytest"
            meta = self.detect_project_type()
            if meta.get("runner") in ("pytest", "unittest", "cargo", "go") or "test" in scripts:
                return meta.get("default_command")
            return None
        if purpose != "run":
            return None
        if "start" in scripts:
            return "npm start"
        if (root / "manage.py").exists():
            return "python3 manage.py runserver"
        for name in ("main.py", "app.py", "run.py"):
            if (root / name).exists():
                return f"python3 {name}"
        return "cargo run" if (root / "Cargo.toml").exists() else "go run ." if (root / "go.mod").exists() else None

    def run(self, command: Optional[str] = None, timeout: int = 120,
            stop: Optional[threading.Event] = None) -> ExecutionResult:
        """Executes the test or run command and parses output."""
        if not command:
            meta = self.detect_project_type()
            command = meta.get("default_command")
            if not command:
                return ExecutionResult(
                    command="none",
                    exit_code=-1,
                    stdout="",
                    stderr="Could not auto-detect run command for project. Please specify command.",
                    success=False,
                    error_summary="No run command detected",
                )

        try:
            exit_code, stdout, stderr = run_command(command, str(self.project_path), timeout, stop)
            success = exit_code == 0

            error_summary = None
            if not success:
                error_summary = self._extract_error_summary(stdout, stderr)

            return ExecutionResult(
                command=command,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                success=success,
                error_summary=error_summary,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                command=command,
                exit_code=-1,
                stdout="",
                stderr=f"Execution timed out after {timeout} seconds",
                success=False,
                error_summary="Command timed out",
            )
        except InterruptedError:
            raise
        except Exception as e:
            return ExecutionResult(
                command=command,
                exit_code=-1,
                stdout="",
                stderr=str(e),
                success=False,
                error_summary=str(e),
            )

    def _extract_error_summary(self, stdout: str, stderr: str) -> str:
        combined = (stderr + "\n" + stdout).strip()

        # Look for Python traceback
        if "Traceback (most recent call last):" in combined:
            parts = combined.split("Traceback (most recent call last):")
            return "Traceback (most recent call last):" + parts[-1].split("\n\n")[0]

        # Look for pytest / assertion errors
        match = re.search(r"FAILED\s+.*", combined)
        if match:
            return combined[match.start():match.start() + 1500]

        # Look for compiler or syntax errors
        lines = combined.splitlines()
        error_lines = [line for line in lines if any(err in line.lower() for err in ["error:", "failed", "exception", "syntaxerror", "importerror", "nameerror", "typeerror"])]
        if error_lines:
            return "\n".join(error_lines[-10:])

        return combined[-1000:]
