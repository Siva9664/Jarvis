"""
Autonomous Error-Fixing Engine for Jarvis.
Iteratively executes projects/tests, parses failures, queries local LLM for code fixes,
patches the code, and re-verifies until tests pass.
"""

import difflib
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console

from agent.jarvis_agent.coding.runner import ExecutionResult, ProjectRunner
from agent.jarvis_agent.memory.sqlite_memory import SQLiteMemory
from agent.jarvis_agent.tools.registry import register_tool
from security.gate import PolicyDenied, no_gate
from shared.llm.ollama_client import OllamaClient

console = Console()

class AutonomousFixer:
    def __init__(self, project_path: str, client: Optional[OllamaClient] = None,
                 perform: Callable[..., Any] = no_gate, stop: Optional[threading.Event] = None):
        """`perform` (PolicyGate.performer) runs each command and each patch through the policy gate."""
        self.perform = perform
        self.stop = stop
        self.project_path = Path(project_path).expanduser().resolve()
        self.runner = ProjectRunner(str(self.project_path))
        self.client = client or OllamaClient()
        self.memory = SQLiteMemory()

    def _find_referenced_files(self, error_trace: str) -> List[Path]:
        """Finds files located inside the project that appear in the error traceback."""
        found = []
        # Pattern for Python tracebacks: File "...", line X
        matches = re.findall(r'File\s+"([^"]+)"', error_trace)
        for filepath in matches:
            p = Path(filepath)
            if not p.is_absolute():
                p = (self.project_path / p).resolve()
            if p.exists() and p.is_file():
                try:
                    # Only touch files within the project directory
                    p.relative_to(self.project_path)
                    if p not in found:
                        found.append(p)
                except ValueError:
                    pass

        # If no file identified via traceback, check all python files in project
        if not found:
            py_files = list(self.project_path.glob("*.py"))
            found = py_files[:3]

        return found

    def fix_and_verify(
        self,
        command: Optional[str] = None,
        max_iterations: int = 5,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Main autonomous loop: Run -> Traceback -> Fix -> Re-test.
        """
        changes_log: List[Dict[str, Any]] = []
        command = command or self.runner.detect_project_type().get("default_command")
        if not command:
            return {"success": False, "iterations": 0, "changes": [],
                    "error": "Could not work out how to run this project. Please give the command."}

        if verbose:
            console.print(f"[bold cyan]🔍 Starting Autonomous Runner & Fixer on:[/] {self.project_path}")

        for iteration in range(1, max_iterations + 1):
            if verbose:
                console.print(f"\n[bold yellow]─── Iteration {iteration}/{max_iterations} ───[/]")

            result: ExecutionResult = self.perform(
                "run_project_command", {"command": command, "cwd": str(self.project_path)},
                lambda: self.runner.run(command=command, stop=self.stop))

            if result.success:
                msg = f"✅ Project command succeeded with exit code 0 on iteration {iteration}!"
                if verbose:
                    console.print(f"[bold green]{msg}[/]")
                self.memory.log_task(
                    title=f"Autonomous Fix: {self.project_path.name}",
                    status="SUCCESS",
                    project_path=str(self.project_path),
                    log=f"Fixed in {iteration} iterations. Changes: {len(changes_log)}",
                )
                return {
                    "success": True,
                    "iterations": iteration,
                    "final_output": result.stdout,
                    "changes": changes_log,
                    "message": msg,
                }

            # Failure detected
            if verbose:
                console.print(f"[bold red]❌ Execution failed (exit code {result.exit_code})[/]")
                console.print(f"[dim]{result.error_summary or result.stderr[:300]}[/]")

            relevant_files = self._find_referenced_files(result.error_summary or result.stderr)
            if not relevant_files:
                return {
                    "success": False,
                    "iterations": iteration,
                    "error": "Could not identify project files responsible for the failure.",
                    "raw_output": result.stderr or result.stdout,
                }

            # Target primary suspect file
            target_file = relevant_files[0]
            if verbose:
                console.print(f"[bold blue]Targeting file for repair:[/] {target_file.name}")

            with open(target_file, "r", encoding="utf-8", errors="replace") as f:
                original_code = f.read()

            prompt = f"""You are Jarvis, an expert software debugging agent.
The project failed with the following error:
--- ERROR OUTPUT ---
{result.error_summary or result.stderr or result.stdout}
--------------------

Here is the current content of '{target_file.name}':
```python
{original_code}
```

TASK:
Analyze the error carefully and produce the complete, corrected code for '{target_file.name}'.
Rules:
1. Return ONLY the complete corrected file content wrapped inside a single ```python ... ``` code block.
2. Do not include markdown conversational text or explanations outside the code block.
3. Fix the specific error without breaking existing functionality.
"""

            response = self.client.chat(
                messages=[
                    {"role": "system", "content": "You are an autonomous code repair agent. Always return code in ```python ... ``` fences."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )

            assistant_msg = response.get("message", {}).get("content", "")

            # Extract code block
            code_match = re.search(r"```(?:python)?\s*([\s\S]*?)```", assistant_msg)
            if code_match:
                new_code = code_match.group(1).rstrip() + "\n"
            else:
                new_code = assistant_msg.strip() + "\n"

            if new_code.strip() and new_code.strip() != original_code.strip():
                diff = "".join(difflib.unified_diff(original_code.splitlines(True), new_code.splitlines(True),
                                                    target_file.name, target_file.name))

                def apply_patch(path: Path = target_file, code: str = new_code) -> None:
                    path.write_text(code, encoding="utf-8")

                try:  # written by a model from program output, so never trusted
                    self.perform("write_file", {"file_path": str(target_file), "content": new_code, "diff": diff},
                                 apply_patch, untrusted=True)
                except PolicyDenied as exc:
                    return {"success": False, "iterations": iteration, "changes": changes_log,
                            "error": f"The change to {target_file.name} was not made: {exc}", "proposed_diff": diff}

                change_entry = {
                    "iteration": iteration,
                    "file": str(target_file),
                    "error_fixed": result.error_summary[:150] if result.error_summary else "Execution error",
                }
                changes_log.append(change_entry)
                if verbose:
                    console.print(f"[green]Applied patch to {target_file.name}[/]. Re-running verification...")
            else:
                if verbose:
                    console.print("[yellow]Model proposed no functional changes. Retrying...[/]")

        # If loop exhausts without success
        fail_msg = f"Failed to resolve errors after {max_iterations} iterations."
        self.memory.log_task(
            title=f"Autonomous Fix: {self.project_path.name}",
            status="FAILED",
            project_path=str(self.project_path),
            log=fail_msg,
        )
        return {
            "success": False,
            "iterations": max_iterations,
            "error": fail_msg,
            "changes": changes_log,
        }


@register_tool(
    name="run_and_fix_project",
    description="Autonomously runs tests/commands on a coding project, captures any errors/tracebacks, inspects code, applies fixes, and re-verifies until the project passes.",
    dangerous=True,
    confirm_prompt="Run project and automatically patch errors",
)
def run_and_fix_project(project_path: str, command: Optional[str] = None, max_iterations: int = 5,
                        _perform: Callable[..., Any] = no_gate) -> Dict[str, Any]:
    fixer = AutonomousFixer(project_path=project_path, perform=_perform)
    return fixer.fix_and_verify(command=command, max_iterations=max_iterations, verbose=False)
