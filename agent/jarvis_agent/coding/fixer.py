"""
Autonomous Error-Fixing Engine for Jarvis.
Iteratively executes projects/tests, parses failures, queries local LLM for code fixes,
patches the code, and re-verifies until tests pass.
"""

import difflib
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console

from agent.jarvis_agent.coding.patching import (
    PATCH_SYSTEM,
    extract_code,
    failure_files,
    is_test_file,
    patch_problem,
    patch_prompt,
)
from agent.jarvis_agent.coding.runner import ExecutionResult, ProjectRunner
from agent.jarvis_agent.coding.sandbox import Rules
from agent.jarvis_agent.coding.workspace import WorkspaceError, Workspaces
from agent.jarvis_agent.memory.sqlite_memory import SQLiteMemory
from agent.jarvis_agent.tools.registry import register_tool
from security.gate import PolicyDenied, no_gate
from shared.llm.ollama_client import OllamaClient

console = Console()

class AutonomousFixer:
    def __init__(self, project_path: str, client: Optional[OllamaClient] = None,
                 perform: Callable[..., Any] = no_gate, stop: Optional[threading.Event] = None,
                 workspaces: Optional[Workspaces] = None, rules: Rules = Rules()):  # noqa: B008 - frozen
        """`perform` (PolicyGate.performer) runs each command and each patch through the policy gate."""
        self.perform = perform
        self.stop = stop
        self.rules = rules
        self.workspaces = workspaces or Workspaces()
        self.project_path = Path(project_path).expanduser().resolve()
        self.runner = ProjectRunner(str(self.project_path), self.rules)
        self.client = client or OllamaClient()
        self.memory = SQLiteMemory()

    def _find_referenced_files(self, error_trace: str) -> List[Path]:
        """Project files behind the failure. Empty when the output does not name any: nothing is guessed."""
        return [self.project_path / f for f in failure_files(self.project_path, error_trace)]

    def fix_and_verify(
        self,
        command: Optional[str] = None,
        max_iterations: int = 5,
        verbose: bool = True,
        uncommitted: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Fix the project on a separate branch (see `workspace`). Its own folder is never written to.

        `uncommitted` lists the uncommitted files the owner agreed to copy to that branch.
        """
        command = command or self.runner.detect_project_type().get("default_command")
        if not command:
            return {"success": False, "iterations": 0, "changes": [],
                    "error": "Could not work out how to run this project. Please give the command."}
        try:
            space = self.workspaces.create(self.project_path, approved=uncommitted)
        except WorkspaceError as exc:
            return {"success": False, "iterations": 0, "changes": [], "error": f"{exc}."}
        owner_path, kept = self.project_path, False
        self.project_path, self.runner = Path(space.path), ProjectRunner(space.path, self.rules)
        try:
            result = self._fix(command, max_iterations, verbose, owner_path)
            if result["success"] and result["changes"]:
                result.update(self.workspaces.keep(space.id))
                kept = True
                result["message"] += f" The fix is on branch {space.branch} for your review; nothing was merged."
            return result
        finally:
            self.project_path, self.runner = owner_path, ProjectRunner(str(owner_path), self.rules)
            if not kept:
                self.workspaces.discard(space.id)

    def _fix(self, command: str, max_iterations: int, verbose: bool, owner_path: Path) -> Dict[str, Any]:
        """
        Main autonomous loop: Run -> Traceback -> Fix -> Re-test.
        """
        changes_log: List[Dict[str, Any]] = []
        if verbose:
            console.print(f"[bold cyan]🔍 Starting Autonomous Runner & Fixer on:[/] {owner_path}")

        for iteration in range(1, max_iterations + 1):
            if verbose:
                console.print(f"\n[bold yellow]─── Iteration {iteration}/{max_iterations} ───[/]")

            result: ExecutionResult = self.perform(
                "run_project_command", {"command": command, "cwd": str(self.project_path)},
                lambda: self.runner.run(command=command, stop=self.stop))
            self.workspaces.tested(self.project_path, result.success)

            if result.success:
                msg = f"✅ Project command succeeded with exit code 0 on iteration {iteration}!"
                if verbose:
                    console.print(f"[bold green]{msg}[/]")
                self.memory.log_task(
                    title=f"Autonomous Fix: {owner_path.name}",
                    status="SUCCESS",
                    project_path=str(owner_path),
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

            relevant_files = [f for f in self._find_referenced_files(result.error_summary or result.stderr)
                              if not is_test_file(f.relative_to(self.project_path).as_posix())]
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

            prompt = patch_prompt(target_file.name, original_code,
                                  result.error_summary or result.stderr or result.stdout)

            response = self.client.chat(
                messages=[
                    {"role": "system", "content": PATCH_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )

            assistant_msg = response.get("message", {}).get("content", "")

            new_code = extract_code(assistant_msg)
            problem = patch_problem(target_file.name, original_code, new_code)
            if problem is None:
                diff = "".join(difflib.unified_diff(original_code.splitlines(True), new_code.splitlines(True),
                                                    target_file.name, target_file.name))

                def apply_patch(path: Path = target_file, code: str = new_code) -> None:
                    path.write_text(code, encoding="utf-8")
                    self.workspaces.patched(path)

                try:  # written by a model from program output, so never trusted
                    self.perform("write_file", {"file_path": str(target_file), "content": new_code, "diff": diff},
                                 apply_patch, untrusted=True)
                except PolicyDenied as exc:
                    return {"success": False, "iterations": iteration, "changes": changes_log,
                            "error": f"The change to {target_file.name} was not made: {exc}", "proposed_diff": diff}

                change_entry = {
                    "iteration": iteration,
                    "file": target_file.relative_to(self.project_path).as_posix(),
                    "error_fixed": result.error_summary[:150] if result.error_summary else "Execution error",
                }
                changes_log.append(change_entry)
                if verbose:
                    console.print(f"[green]Applied patch to {target_file.name}[/]. Re-running verification...")
            else:
                if verbose:
                    console.print(f"[yellow]No usable change: {problem}. Retrying...[/]")

        # If loop exhausts without success
        fail_msg = f"Failed to resolve errors after {max_iterations} iterations."
        self.memory.log_task(
            title=f"Autonomous Fix: {owner_path.name}",
            status="FAILED",
            project_path=str(owner_path),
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
