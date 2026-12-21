"""Run one project command so that it can be stopped, together with everything it started."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from typing import Dict, Optional, Sequence, Tuple, Union

_OWN_SECRETS = ("SECRET", "TOKEN", "PIN", "PASSWORD", "KEY")


def child_env() -> Dict[str, str]:
    """The environment for commands JARVIS runs, without JARVIS's own secrets."""
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("JARVIS_") and any(s in k for s in _OWN_SECRETS))}
    env["COLUMNS"] = "200"  # without a terminal, pytest cuts "expected ..." off at 80: the part a fix depends on
    return env


def kill_tree(pid: int) -> None:
    try:
        if hasattr(os, "killpg"):
            os.killpg(pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_command(command: Union[str, Sequence[str]], cwd: str, timeout: float, stop: Optional[threading.Event] = None,
                env: Optional[Dict[str, str]] = None) -> Tuple[int, str, str]:
    """(exit code, stdout, stderr). Raises subprocess.TimeoutExpired, or InterruptedError when `stop` is set."""
    proc = subprocess.Popen(command, shell=isinstance(command, str), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", cwd=cwd, start_new_session=True,
                            env=child_env() if env is None else env)
    deadline = time.monotonic() + timeout
    while True:
        try:
            out, err = proc.communicate(timeout=0.2)
            return proc.returncode, out, err
        except subprocess.TimeoutExpired:
            stopped = stop is not None and stop.is_set()
            if not stopped and time.monotonic() < deadline:
                continue
            kill_tree(proc.pid)
            proc.communicate()
            if stopped:
                raise InterruptedError("stopped") from None
            raise subprocess.TimeoutExpired(command, timeout) from None
