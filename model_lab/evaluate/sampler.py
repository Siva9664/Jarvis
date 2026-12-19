"""Machine load while a benchmark runs: CPU %, lowest free RAM, highest temperature, battery drain."""

from __future__ import annotations

import statistics
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional


def battery_watts(root: Path = Path("/sys/class/power_supply")) -> Optional[float]:
    """Discharge power. None on AC: a laptop on the charger cannot measure its own consumption this way."""
    for bat in sorted(root.glob("BAT*")):
        try:
            if (bat / "status").read_text().strip() != "Discharging":
                continue
            if (bat / "power_now").is_file():
                return int((bat / "power_now").read_text()) / 1e6
            return int((bat / "current_now").read_text()) * int((bat / "voltage_now").read_text()) / 1e12
        except (OSError, ValueError):
            continue
    return None


class ResourceSampler:
    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.cpu: List[float] = []
        self.ram: List[int] = []
        self.temp: List[float] = []
        self.watts: List[float] = []

    def _loop(self) -> None:
        import psutil

        from intelligence.hardware import _max_temp

        psutil.cpu_percent(None)
        while not self._stop.wait(self.interval_s):
            self.cpu.append(psutil.cpu_percent(None))
            self.ram.append(int(psutil.virtual_memory().available / 2**20))
            temp, watts = _max_temp(), battery_watts()
            if temp is not None:
                self.temp.append(temp)
            if watts is not None:
                self.watts.append(watts)

    def __enter__(self) -> "ResourceSampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> Dict[str, Any]:
        return {"samples": len(self.cpu),
                "cpu_percent_mean": round(statistics.mean(self.cpu), 1) if self.cpu else None,
                "ram_available_min_mb": min(self.ram) if self.ram else None,
                "temp_c_max": max(self.temp) if self.temp else None,
                "battery_watts_mean": round(statistics.mean(self.watts), 1) if self.watts else None}
