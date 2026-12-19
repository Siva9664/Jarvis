"""Slow down guessing: after a few failures a name is locked, twice as long each time, until it succeeds."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable, Optional, Tuple

MAX_FAILURES = 5
MAX_NAMES = 10_000  # so that made-up names cannot fill the memory


class AttemptLimiter:
    def __init__(self, base_seconds: float, max_failures: int = MAX_FAILURES, clock=time.monotonic,
                 on_lockout: Optional[Callable[[str, float], None]] = None):
        self.base_seconds, self.max_failures, self._clock = base_seconds, max_failures, clock
        self.on_lockout = on_lockout  # (name, seconds), for the audit log
        self._state: "OrderedDict[str, Tuple[int, float, int]]" = OrderedDict()  # failures, locked until, lockouts
        self._lock = threading.Lock()

    def locked_for(self, name: str) -> float:
        with self._lock:
            return max(0.0, self._state.get(name, (0, 0.0, 0))[1] - self._clock())

    def succeeded(self, name: str) -> None:
        with self._lock:
            self._state.pop(name, None)

    def failed(self, name: str) -> float:
        """Count a failure. Returns how long the name is locked now, or 0."""
        seconds = 0.0
        with self._lock:
            failures, until, lockouts = self._state.pop(name, (0, 0.0, 0))
            failures += 1
            if failures >= self.max_failures:
                seconds = self.base_seconds * 2 ** min(lockouts, 10)
                failures, until, lockouts = 0, self._clock() + seconds, lockouts + 1
            self._state[name] = (failures, until, lockouts)
            while len(self._state) > MAX_NAMES:
                self._state.popitem(last=False)
        if seconds and self.on_lockout is not None:
            self.on_lockout(name, seconds)
        return seconds
