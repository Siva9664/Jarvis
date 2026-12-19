"""
Autonomous Multi-Language Debugger with Recovery Checkpoints.
Safely inspects code, creates backups, applies local model corrections, and verifies.
"""

import re
import shutil
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent.jarvis_agent.coding.multi_runner import ExecutionOutcome, UniversalProjectRunner
from security.gate import no_gate
from shared.llm.ollama_client import OllamaClient


class AutonomousDebuggerEngine:
    def __init__(self, project_path: str, model: Optional[str] = None, perform: Callable[..., Any] = no_gate):
        self.perform = perform  # PolicyGate.performer: runs each command and each patch through the policy gate
        self.project_path = Path(project_path).expanduser().resolve()
        self.runner = UniversalProjectRunner(str(self.project_path))
        self.client = OllamaClient(model=model)
        self.backup_dir: Optional[Path] = None

    def create_recovery_checkpoint(self) -> Path:
        """Creates a timestamped snapshot of the project before modifications."""
        ts = int(time.time())
        backup_name = f".jarvis_checkpoint_{ts}"
        self.backup_dir = self.project_path.parent / backup_name

        # Exclude giant directories like venv, node_modules, .git
        shutil.copytree(
            self.project_path,
            self.backup_dir,
            ignore=shutil.ignore_patterns("venv", "node_modules", ".git", "__pycache__", ".vite", ".cargo", "target"),
            dirs_exist_ok=True,
        )
        return self.backup_dir

    def restore_from_checkpoint(self):
        """Restores the project to its state before any modifications."""
        if self.backup_dir and self.backup_dir.exists():
            for item in self.backup_dir.iterdir():
                dest = self.project_path / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)

    def cleanup_checkpoint(self):
        """Removes the checkpoint after successful verification."""
        if self.backup_dir and self.backup_dir.exists():
            shutil.rmtree(self.backup_dir, ignore_errors=True)
            self.backup_dir = None

    def _run(self, command: Optional[str]) -> ExecutionOutcome:
        return self.perform("run_project_command", {"command": command, "cwd": str(self.project_path)},
                            lambda: self.runner.run_command(command))

    def debug_and_verify(
        self,
        command: Optional[str] = None,
        max_iterations: int = 4,
    ) -> Dict[str, Any]:
        """Runs the project, diagnoses errors, patches code, and verifies."""
        inspection = self.runner.inspect()
        cmd = command or inspection.detected_command

        # Initial Run
        outcome: ExecutionOutcome = self._run(cmd)
        if outcome.success:
            return {
                "success": True,
                "status": "PASSING_NO_CHANGES_NEEDED",
                "message": "Project is already passing with 0 errors.",
                "output": outcome.stdout,
            }

        # Failure: Create checkpoint
        self.create_recovery_checkpoint()
        applied_fixes: List[Dict[str, Any]] = []

        try:
            for iteration in range(1, max_iterations + 1):
                if outcome.success:
                    self.cleanup_checkpoint()
                    return {
                        "success": True,
                        "status": "SUCCESSFULLY_FIXED",
                        "iterations": iteration - 1,
                        "fixes": applied_fixes,
                        "final_output": outcome.stdout,
                        "message": f"All errors successfully diagnosed and resolved in {iteration - 1} iterations.",
                    }

                # Find culprit file
                diag = outcome.error_summary or outcome.stderr
                files = self._find_relevant_files(diag)
                if not files:
                    break

                target_file = files[0]
                with open(target_file, "r", encoding="utf-8", errors="replace") as f:
                    original_code = f.read()

                prompt = f"""You are JARVIS autonomous code repair engine.
Language: {inspection.language}
Framework: {inspection.framework}
Execution Command: {cmd}

The project failed with the following diagnostic error:
--- ERROR OUTPUT ---
{diag}
--------------------

Here is '{target_file.name}':
```{inspection.language}
{original_code}
```

Task:
Fix the error completely.
Return ONLY the corrected code inside a single ```{inspection.language} ... ``` code block.
Do not include any conversational explanation.
"""

                resp = self.client.chat(
                    messages=[
                        {"role": "system", "content": "You are an autonomous code repair engine. Always return code in fences."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                )

                reply = resp.get("message", {}).get("content", "")
                match = re.search(r"```(?:\w+)?\s*([\s\S]*?)```", reply)
                new_code = match.group(1).rstrip() + "\n" if match else reply.strip() + "\n"

                if new_code.strip() and new_code.strip() != original_code.strip():
                    self.perform("write_file", {"file_path": str(target_file), "content": new_code},
                                 partial(target_file.write_text, new_code, encoding="utf-8"), untrusted=True)
                    applied_fixes.append({
                        "iteration": iteration,
                        "file": str(target_file),
                        "diagnostic": diag[:200],
                    })

                # Re-run project to test fix
                outcome = self._run(cmd)

            # Check final state
            if outcome.success:
                self.cleanup_checkpoint()
                return {
                    "success": True,
                    "status": "SUCCESSFULLY_FIXED",
                    "iterations": len(applied_fixes),
                    "fixes": applied_fixes,
                    "final_output": outcome.stdout,
                }
            else:
                return {
                    "success": False,
                    "status": "FAILED_TO_RESOLVE",
                    "error": f"Failed to resolve errors after {max_iterations} attempts.",
                    "final_error": outcome.error_summary,
                }

        except Exception as e:
            # Restore to safety checkpoint
            self.restore_from_checkpoint()
            self.cleanup_checkpoint()
            return {"success": False, "error": f"Aborted and restored from checkpoint: {str(e)}"}

    def _find_relevant_files(self, diag: str) -> List[Path]:
        found = []
        matches = re.findall(r'File\s+"([^"]+)"', diag)
        for fp in matches:
            p = Path(fp)
            if not p.is_absolute():
                p = (self.project_path / p).resolve()
            if p.exists() and p.is_file():
                try:
                    p.relative_to(self.project_path)
                    if p not in found:
                        found.append(p)
                except ValueError:
                    pass

        if not found:
            # Look for file:line syntax (e.g. src/index.ts:12:4 or src/main.rs:10)
            matches2 = re.findall(r'([\w/\.\-]+\.(?:py|ts|js|rs|go|java|cpp|c)):[0-9]+', diag)
            for fp in matches2:
                p = (self.project_path / fp).resolve()
                if p.exists() and p.is_file() and p not in found:
                    found.append(p)

        if not found:
            py_files = list(self.project_path.glob("*.py"))
            found = py_files[:2]

        return found
