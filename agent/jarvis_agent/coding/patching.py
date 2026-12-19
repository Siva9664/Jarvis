"""Find the file behind a failure, ask a model for a corrected version, and check the answer before anyone sees it.

Used by the fixer on this device (`fixer.py`) and by the planner when it works on another device.
"""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Dict, Iterator, List, Optional, Set, Tuple

SKIPPED_FOLDERS = ("node_modules", "venv", "site-packages", "__pycache__")
MAX_SEARCHED_FILES = 2000
MAX_FILE_CHARS = 40_000  # a larger file does not fit in the context of a local model

PATCH_SYSTEM = "You are an autonomous code repair agent. Always return code in ```python ... ``` fences."


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    return p.name.startswith("test_") or p.stem.endswith(("_test", ".test", ".spec")) or "tests" in p.parts[:-1]


class _Tests:
    """Finds the source files that define what a failing Python test uses."""

    def __init__(self, root: Path):
        self.root = root
        self._trees: Dict[Path, Optional[ast.Module]] = {}
        self._defined: Dict[str, List[Path]] = {}

    def tree(self, path: Path) -> Optional[ast.Module]:
        if path not in self._trees:
            try:
                self._trees[path] = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, SyntaxError, ValueError):
                self._trees[path] = None
        return self._trees[path]

    def _functions(self, path: Path) -> Dict[str, List[ast.AST]]:
        found: Dict[str, List[ast.AST]] = {}
        for node in ast.walk(self.tree(path) or ast.Module([], [])):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.setdefault(node.name, []).append(node)
        return found

    def failing(self, output: str) -> List[Tuple[Path, str]]:
        """(test file, function), in the order the output names them."""
        named = [(f, t.split("::")[-1]) for f, t in re.findall(r"^(?:FAILED|ERROR)\s+([\w./-]+\.py)::([\w:]+)", output, re.M)]
        named += re.findall(r'File "([^"]+\.py)", line \d+, in (\w+)', output)
        for file, line in re.findall(r"^\s*([\w./-]+\.py):(\d+)", output, re.M):
            for name, nodes in self._functions(self.root / file).items():
                if any(n.lineno <= int(line) <= (n.end_lineno or n.lineno) for n in nodes):
                    named.append((file, name))
        found: List[Tuple[Path, str]] = []
        for file, name in named:
            path = (self.root / file).resolve()
            if path.is_relative_to(self.root) and is_test_file(path.relative_to(self.root).as_posix()) and \
                    name in self._functions(path) and (path, name) not in found:
                found.append((path, name))
        return found

    def _modules(self, test: Path, module: str) -> Iterator[Path]:
        relative = module.replace(".", "/")
        for base in (self.root, test.parent, self.root / "src"):
            for path in (base / f"{relative}.py", base / relative / "__init__.py"):
                if relative and path.is_file():
                    yield path.resolve()

    def _defines(self, path: Path, name: str) -> bool:
        for node in (self.tree(path) or ast.Module([], [])).body:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            if getattr(node, "name", None) == name or any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return True
        return False

    def _definitions(self, name: str) -> List[Path]:
        """Every source file of the project that defines the name at its top level."""
        if name not in self._defined:
            pattern = re.compile(rf"^(?:async\s+def|def|class)\s+{re.escape(name)}\b|^{re.escape(name)}\s*[:=]", re.M)
            found, seen = [], 0
            for folder, folders, files in os.walk(self.root):
                folders[:] = sorted(f for f in folders if not f.startswith(".") and f not in SKIPPED_FOLDERS)
                for file in sorted(f for f in files if f.endswith(".py")):
                    path, seen = Path(folder) / file, seen + 1
                    if seen > MAX_SEARCHED_FILES or path.is_symlink():
                        continue
                    if not is_test_file(path.relative_to(self.root).as_posix()) and \
                            pattern.search(path.read_text(encoding="utf-8", errors="replace")):
                        found.append(path)
            self._defined[name] = found
        return self._defined[name]

    def sources(self, test: Path, function: str, _seen: Optional[Set[Tuple[Path, str]]] = None) -> List[Path]:
        """Where the names used in a test are defined, following helpers and fixtures of the tests themselves."""
        seen = _seen if _seen is not None else set()
        if (test, function) in seen:
            return []
        seen.add((test, function))
        imported: Dict[str, Tuple[str, Optional[str]]] = {}
        for node in ast.walk(self.tree(test) or ast.Module([], [])):
            if isinstance(node, ast.ImportFrom):
                imported.update({a.asname or a.name: (node.module or "", a.name) for a in node.names})
            elif isinstance(node, ast.Import):
                imported.update({a.asname or a.name.split(".")[0]: (a.name if a.asname else a.name.split(".")[0], None)
                                 for a in node.names})
        here = self._functions(test)
        used: List[Tuple[str, Optional[str]]] = []  # (name, attribute)
        for body in here.get(function, []):
            owners = {id(n.value): n.attr for n in ast.walk(body) if isinstance(n, ast.Attribute)}
            names = [(n.lineno, n.col_offset, n.id, owners.get(id(n))) for n in ast.walk(body) if isinstance(n, ast.Name)]
            used += [(name, attribute) for _, _, name, attribute in sorted(names, key=lambda n: n[:2])]
            used += [(a.arg, None) for a in body.args.args]  # fixtures
            used += [(n.attr, None) for n in ast.walk(body) if isinstance(n, ast.Attribute)
                     and isinstance(n.value, ast.Name) and n.value.id == "self"]
        used += [(name, None) for name in ("setUp", "setup_method", "setup_function") if name in here]
        found: List[Path] = []
        for name, attribute in dict.fromkeys(used):
            if name in imported:
                module, original = imported[name]
                files = list(self._modules(test, module))
                if original is not None:
                    inner = list(self._modules(test, f"{module}.{original}".lstrip(".")))  # from package import module
                    files, wanted = (inner, attribute) if inner else (files, original)
                else:
                    wanted = attribute
                if files and wanted and not any(self._defines(f, wanted) for f in files):
                    files = self._definitions(wanted) or files  # passed on from where it is really defined
                found += files
            elif name in here:
                found += self.sources(test, name, seen)
            else:
                for folder in [test.parent, *test.parent.parents]:
                    if not folder.is_relative_to(self.root):
                        break
                    if name in self._functions(folder / "conftest.py"):
                        found += self.sources(folder / "conftest.py", name, seen)
                        break
        return list(dict.fromkeys(found))


def failure_tests(root: Path, output: str, limit: int = 20) -> Dict[str, List[str]]:
    """{source file: the failing tests that use something defined in it}, in the order of the failures."""
    root = root.resolve()
    tests, found = _Tests(root), {}
    for test, function in tests.failing(output)[:limit]:
        for source in tests.sources(test, function):
            name = source.relative_to(root).as_posix() if source.is_relative_to(root) else ""
            if name and not is_test_file(name):
                found.setdefault(name, []).append(f"{test.relative_to(root).as_posix()}::{function}")
    return found


def failure_files(root: Path, output: str, limit: int = 5) -> List[str]:
    """Project files behind a failure, most likely cause first, as paths relative to the project.

    The last project file in a traceback comes first. A failed assertion only names the test, so the files that
    define what the failing tests use come next, then anything else those tests import. Test files come last. Any
    other file whose own assertion failed is a check as well and is left out: "fixing" it would only silence the
    failure.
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
        if real.is_file() and not any(part.startswith(".") or part in SKIPPED_FOLDERS
                                      for part in relative.parts) and relative.as_posix() not in found:
            found.append(relative.as_posix())

    for name in reversed(named):
        add(root / name)
    for source in failure_tests(root, output):
        add(root / source)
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
