"""Find the file behind a failure, ask a model for a corrected version, and check the answer before anyone sees it.

Used by the fixer on this device (`fixer.py`) and by the planner when it works on another device.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path, PurePosixPath
from typing import List, Optional

MAX_FILE_CHARS = 40_000  # a larger file does not fit in the context of a local model

PATCH_SYSTEM = "You are an autonomous code repair agent. Always return code in ```python ... ``` fences."


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    return p.name.startswith("test_") or p.stem.endswith(("_test", ".test", ".spec")) or "tests" in p.parts[:-1]


def failure_files(root: Path, output: str, limit: int = 5) -> List[str]:
    """Project files behind a failure, most likely cause first, as paths relative to the project.

    The last project file in a traceback comes first. A failed assertion only names the test, so the project
    modules that test imports are added. Test files come last. Any other file whose own assertion failed is a check
    as well and is left out: "fixing" it would only silence the failure.
    """
    root = root.resolve()
    named = re.findall(r'File\s+"([^"]+)"', output) + re.findall(r"^\s*([\w./-]+\.\w{1,4}):\d+", output, re.M)
    found: List[str] = []

    def add(path: Path) -> None:
        try:
            real = path.resolve()
            relative = real.relative_to(root)
        except (ValueError, OSError):
            return
        if real.is_file() and not any(part.startswith(".") or part in ("node_modules", "venv", "site-packages")
                                      for part in relative.parts) and relative.as_posix() not in found:
            found.append(relative.as_posix())

    for name in reversed(named):
        add(root / name)
    checks = set(found[:1]) if "AssertionError" in output and found and not is_test_file(found[0]) else set()
    for test in [f for f in found if (f in checks or is_test_file(f)) and f.endswith(".py")]:
        source = (root / test).read_text(encoding="utf-8", errors="replace")
        for module in re.findall(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", source, re.M):
            relative = (module[0] or module[1]).replace(".", "/")
            for base in (root, (root / test).parent, root / "src"):
                for candidate in (base / f"{relative}.py", base / relative / "__init__.py"):
                    if candidate.is_file():
                        add(candidate)
    return sorted((f for f in found if f not in checks), key=is_test_file)[:limit]


def patch_prompt(name: str, code: str, error: str, failed_before: Optional[str] = None) -> str:
    earlier = f"\nAn earlier correction did not work:\n{failed_before}\n" if failed_before else ""
    return f"""You are Jarvis, an expert software debugging agent.
The project failed with the following error:
--- ERROR OUTPUT ---
{error[-6000:]}
--------------------
{earlier}
Here is the current content of '{name}':
```
{code}
```

TASK:
Analyze the error carefully and produce the complete, corrected code for '{name}'.
Rules:
1. Return ONLY the complete corrected file content wrapped inside a single ```python ... ``` code block.
2. Do not include markdown conversational text or explanations outside the code block.
3. Fix the specific error without breaking existing functionality.
"""


def extract_code(answer: str) -> str:
    match = re.search(r"```[\w+-]*[ \t]*\n([\s\S]*?)```", answer) or re.search(r"```(?:python)?\s*([\s\S]*?)```", answer)
    return (match.group(1).rstrip() if match else answer.strip()) + "\n"


def patch_problem(name: str, before: str, after: str) -> Optional[str]:
    """Why a proposed file must not even be offered to the owner, or None."""
    if not after.strip():
        return "the model returned nothing"
    if after.strip() == before.strip():
        return "the model proposed no change"
    if len(before) > 400 and len(after) < len(before) * 0.5:
        return "the model returned only part of the file"
    try:
        if name.endswith(".py"):
            ast.parse(after)
        elif name.endswith(".json"):
            json.loads(after)
    except (SyntaxError, ValueError) as exc:
        return f"the proposed file is not valid: {exc}"
    return None
