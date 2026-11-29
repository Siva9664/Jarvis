"""
Base Operating System Adapter for Distributed JARVIS Agents.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import os
import platform
import shutil
import psutil

class BaseOSAdapter(ABC):
    @abstractmethod
    def get_capabilities(self) -> List[str]:
        """Returns list of supported capabilities (e.g. 'shell', 'wayland_gui', 'nvidia_gpu')."""
        pass

    @abstractmethod
    def get_gpu_info(self) -> Tuple[bool, Optional[str]]:
        """Returns (has_gpu, gpu_name)."""
        pass

    def get_system_vitals(self) -> Dict[str, Any]:
        """Gathers cross-platform hardware vitals."""
        disk = psutil.disk_usage(os.path.expanduser("~"))
        mem = psutil.virtual_memory()
        has_gpu, gpu_name = self.get_gpu_info()
        
        return {
            "os_name": platform.system(),
            "os_version": platform.release(),
            "arch": platform.machine(),
            "cpu_cores": psutil.cpu_count(logical=True) or 1,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_total_mb": int(mem.total / (1024 * 1024)),
            "ram_used_mb": int(mem.used / (1024 * 1024)),
            "disk_free_gb": round(disk.free / (1024 * 1024 * 1024), 2),
            "has_gpu": has_gpu,
            "gpu_name": gpu_name,
        }
