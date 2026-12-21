"""Hardware, accelerator, power and thermal detection.

Works on Linux, Windows, macOS and Android (Termux/Chaquopy); every probe is
best-effort and never raises. Used for model selection and to decide whether
training may run (power, thermals).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a core dependency
    psutil = None


@dataclass
class Accelerator:
    kind: str  # "cuda", "rocm", "intel_igpu", "apple_mps", "npu"
    name: str
    memory_mb: Optional[int] = None
    trainable: bool = False  # usable by PyTorch for fine-tuning
    memory_free_mb: Optional[int] = None


@dataclass
class HardwareProfile:
    os: str
    arch: str
    is_android: bool
    cpu_cores: int
    cpu_model: str
    ram_total_mb: int
    ram_available_mb: int
    disk_free_gb: float
    accelerators: List[Accelerator] = field(default_factory=list)
    battery_percent: Optional[float] = None
    on_ac_power: Optional[bool] = None
    max_temp_c: Optional[float] = None
    os_name: str = ""

    @property
    def best_gpu_memory_mb(self) -> int:
        return max((a.memory_mb or 0 for a in self.accelerators if a.trainable), default=0)

    @property
    def free_gpu_memory_mb(self) -> Optional[int]:
        """Of the GPU with the most free memory. None when no driver says."""
        return max((a.memory_free_mb for a in self.accelerators if a.trainable and a.memory_free_mb is not None), default=None)

    @property
    def has_trainable_gpu(self) -> bool:
        return any(a.trainable for a in self.accelerators)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["best_gpu_memory_mb"] = self.best_gpu_memory_mb
        return d


def _run(cmd: List[str], timeout: float = 5.0) -> str:
    if not shutil.which(cmd[0]):
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia() -> List[Accelerator]:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    accs = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            accs.append(Accelerator("cuda", parts[0], int(parts[1]), trainable=True,
                                    memory_free_mb=int(parts[2]) if parts[2].isdigit() else None))
    return accs


def _rocm() -> List[Accelerator]:
    out = _run(["rocm-smi", "--showproductname"])
    return [Accelerator("rocm", line.split(":")[-1].strip(), None, trainable=True)
            for line in out.splitlines() if "Card series" in line]


def _drm_igpu() -> List[Accelerator]:
    """Integrated GPUs on Linux via sysfs vendor ids (Intel 0x8086, AMD 0x1002)."""
    accs = []
    for vendor_file in Path("/sys/class/drm").glob("card[0-9]/device/vendor"):
        try:
            vendor = vendor_file.read_text().strip()
        except OSError:
            continue
        if vendor == "0x8086":
            accs.append(Accelerator("intel_igpu", "Intel integrated GPU", None, trainable=False))
    return accs


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _max_temp() -> Optional[float]:
    if psutil is None or not hasattr(psutil, "sensors_temperatures"):
        return None
    try:
        temps = psutil.sensors_temperatures() or {}
    except Exception:  # noqa: BLE001
        return None
    readings = [t.current for entries in temps.values() for t in entries if t.current]
    return max(readings) if readings else None


def _os_name() -> str:
    """What people call the system: "Ubuntu 24.04", "Windows 11"."""
    try:
        release = platform.freedesktop_os_release()
        return f"{release.get('NAME', '')} {release.get('VERSION_ID', '')}".strip()
    except (OSError, AttributeError):
        return f"{platform.system()} {platform.release()}".strip()


def detect() -> HardwareProfile:
    is_android = "ANDROID_ROOT" in os.environ or "ANDROID_DATA" in os.environ
    vm = psutil.virtual_memory() if psutil else None
    try:
        disk_free = shutil.disk_usage(Path.home()).free / 1e9
    except OSError:
        disk_free = 0.0
    battery = None
    try:
        battery = psutil.sensors_battery() if psutil else None
    except Exception:  # noqa: BLE001
        battery = None
    accs = _nvidia() + _rocm() + _drm_igpu()
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        accs.append(Accelerator("apple_mps", "Apple Silicon GPU", None, trainable=True))
    return HardwareProfile(
        os="android" if is_android else platform.system().lower(),
        os_name="Android" if is_android else _os_name(),
        arch=platform.machine(),
        is_android=is_android,
        cpu_cores=os.cpu_count() or 1,
        cpu_model=_cpu_model(),
        ram_total_mb=int(vm.total / 2**20) if vm else 0,
        ram_available_mb=int(vm.available / 2**20) if vm else 0,
        disk_free_gb=round(disk_free, 1),
        accelerators=accs,
        battery_percent=battery.percent if battery else None,
        on_ac_power=battery.power_plugged if battery else None,
        max_temp_c=_max_temp(),
    )


def training_allowed(hw: HardwareProfile, min_battery: float = 80.0, max_temp_c: float = 80.0) -> tuple[bool, str]:
    """Gate for on-device training: must be plugged in (or no battery), charged and cool."""
    if hw.battery_percent is not None:
        if not hw.on_ac_power:
            return False, "on battery power"
        if hw.battery_percent < min_battery:
            return False, f"battery {hw.battery_percent:.0f}% < {min_battery:.0f}%"
    if hw.max_temp_c is not None and hw.max_temp_c > max_temp_c:
        return False, f"temperature {hw.max_temp_c:.0f}C > {max_temp_c:.0f}C"
    if hw.ram_available_mb < 2048:
        return False, f"only {hw.ram_available_mb} MB RAM available"
    return True, "ok"
