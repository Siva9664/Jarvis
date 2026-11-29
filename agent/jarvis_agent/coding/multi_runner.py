"""
Universal Multi-Language Project Runner and Environment Inspector.
Detects language, framework, dependencies, virtual environments, and startup commands.
"""

import os
import subprocess
import re
from pathlib import Path
from typing import Dict, Any, Optional, List
from pydantic import BaseModel

class ProjectInspection(BaseModel):
    project_path: str
    language: str
    framework: str
    dependency_manager: str
    detected_command: Optional[str] = None
    virtual_env_path: Optional[str] = None
    has_git: bool = False

class ExecutionOutcome(BaseModel):
    command: str
    exit_code: int
    stdout: str
    stderr: str
    success: bool
    error_summary: Optional[str] = None

class UniversalProjectRunner:
    def __init__(self, project_path: str):
        self.project_path = Path(project_path).expanduser().resolve()

    def inspect(self) -> ProjectInspection:
        if not self.project_path.exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="unknown",
                framework="none",
                dependency_manager="none",
                detected_command=None,
            )

        has_git = (self.project_path / ".git").exists()
        
        # 1. Python ecosystem
        if (self.project_path / "manage.py").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="python",
                framework="django",
                dependency_manager="pip/poetry",
                detected_command="python3 manage.py test",
                has_git=has_git,
            )
        if (self.project_path / "pytest.ini").exists() or any(self.project_path.glob("**/test_*.py")):
            return ProjectInspection(
                project_path=str(self.project_path),
                language="python",
                framework="pytest",
                dependency_manager="pip",
                detected_command="python3 -m pytest",
                has_git=has_git,
            )
        if (self.project_path / "pyproject.toml").exists() or (self.project_path / "requirements.txt").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="python",
                framework="standard",
                dependency_manager="pip",
                detected_command="python3 -m unittest discover",
                has_git=has_git,
            )
        py_files = list(self.project_path.glob("*.py"))
        if py_files:
            return ProjectInspection(
                project_path=str(self.project_path),
                language="python",
                framework="script",
                dependency_manager="pip",
                detected_command=f"python3 {py_files[0].name}",
                has_git=has_git,
            )

        # 2. Node / TypeScript / React
        if (self.project_path / "package.json").exists():
            framework = "node"
            if (self.project_path / "tsconfig.json").exists():
                framework = "typescript"
            if (self.project_path / "vite.config.ts").exists() or (self.project_path / "src" / "App.tsx").exists():
                framework = "react"
            return ProjectInspection(
                project_path=str(self.project_path),
                language="javascript/typescript",
                framework=framework,
                dependency_manager="npm",
                detected_command="npm test",
                has_git=has_git,
            )

        # 3. Rust
        if (self.project_path / "Cargo.toml").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="rust",
                framework="cargo",
                dependency_manager="cargo",
                detected_command="cargo test",
                has_git=has_git,
            )

        # 4. Go
        if (self.project_path / "go.mod").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="go",
                framework="go-module",
                dependency_manager="go",
                detected_command="go test ./...",
                has_git=has_git,
            )

        # 5. Java (Maven / Gradle)
        if (self.project_path / "pom.xml").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="java",
                framework="maven",
                dependency_manager="maven",
                detected_command="mvn test",
                has_git=has_git,
            )
        if (self.project_path / "build.gradle").exists() or (self.project_path / "build.gradle.kts").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="java/kotlin",
                framework="gradle",
                dependency_manager="gradle",
                detected_command="./gradlew test",
                has_git=has_git,
            )

        # 6. C / C++
        if (self.project_path / "CMakeLists.txt").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="c/c++",
                framework="cmake",
                dependency_manager="cmake",
                detected_command="cmake --build build && ctest --test-dir build",
                has_git=has_git,
            )
        if (self.project_path / "Makefile").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="c/c++",
                framework="make",
                dependency_manager="make",
                detected_command="make test || make",
                has_git=has_git,
            )

        # 7. Docker
        if (self.project_path / "Dockerfile").exists() or (self.project_path / "docker-compose.yml").exists():
            return ProjectInspection(
                project_path=str(self.project_path),
                language="docker",
                framework="container",
                dependency_manager="docker",
                detected_command="docker build -t test-build .",
                has_git=has_git,
            )

        return ProjectInspection(
            project_path=str(self.project_path),
            language="unknown",
            framework="generic",
            dependency_manager="none",
            detected_command=None,
            has_git=has_git,
        )

    def run_command(self, command: Optional[str] = None, timeout: int = 180) -> ExecutionOutcome:
        cmd = command
        if not cmd:
            inspection = self.inspect()
            cmd = inspection.detected_command

        if not cmd:
            return ExecutionOutcome(
                command="none",
                exit_code=-1,
                stdout="",
                stderr="No executable command detected. Please supply a command.",
                success=False,
                error_summary="No command detected",
            )

        try:
            res = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(self.project_path),
            )
            success = res.returncode == 0
            err_summary = self._extract_diagnostics(res.stdout, res.stderr) if not success else None

            return ExecutionOutcome(
                command=cmd,
                exit_code=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                success=success,
                error_summary=err_summary,
            )
        except subprocess.TimeoutExpired:
            return ExecutionOutcome(
                command=cmd,
                exit_code=-1,
                stdout="",
                stderr=f"Command timed out after {timeout} seconds.",
                success=False,
                error_summary="Command timed out",
            )
        except Exception as e:
            return ExecutionOutcome(
                command=cmd,
                exit_code=-1,
                stdout="",
                stderr=str(e),
                success=False,
                error_summary=str(e),
            )

    def _extract_diagnostics(self, stdout: str, stderr: str) -> str:
        combined = (stderr + "\n" + stdout).strip()

        # Python Tracebacks
        if "Traceback (most recent call last):" in combined:
            parts = combined.split("Traceback (most recent call last):")
            return "Traceback (most recent call last):" + parts[-1].split("\n\n")[0]

        # Pytest / Vitest / Jest Failures
        match = re.search(r"(FAILED|FAIL|Error:)\s+.*", combined)
        if match:
            return combined[match.start():match.start() + 2000]

        # Compiler errors (Rust, Go, GCC, Maven)
        lines = combined.splitlines()
        diag = [l for l in lines if any(k in l.lower() for k in ["error[", "error:", "syntaxerror", "cannot find", "failed to build"])]
        if diag:
            return "\n".join(diag[-15:])

        return combined[-1500:]
