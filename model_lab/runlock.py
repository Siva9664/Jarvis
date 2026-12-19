"""An exclusive lock file: one trainer per run directory, one heavy lab job per machine.

The kernel drops the lock when the process dies, so a crash or power cut never leaves a stale lock.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None


class AlreadyRunning(RuntimeError):
    pass


class RunLock:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._fh = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+")  # noqa: SIM115 - held until __exit__
        for attempt in range(5):  # a status probe holds the lock for an instant; don't fail on that
            try:
                self._acquire()
                break
            except OSError as exc:
                if attempt < 4:
                    time.sleep(0.05)
                    continue
                self._fh.seek(0)
                owner = self._fh.read().strip() or "unknown"
                self._fh.close()
                raise AlreadyRunning(f"{self.path} is held by pid {owner}") from exc
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(str(os.getpid()))
        self._fh.flush()
        return self

    def _acquire(self) -> None:
        if fcntl is not None:
            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:  # pragma: no cover - Windows
            import msvcrt

            self._fh.seek(0)
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)

    def __exit__(self, *exc) -> None:
        if self._fh:
            self._fh.close()
