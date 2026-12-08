"""
EndeavourOS / Arch / KDE Plasma Wayland OS Adapter.
Handles Wayland capability detection and native Linux desktop automation tools.
"""

import os
import shutil
import subprocess
from typing import List, Optional, Tuple

from agent.jarvis_agent.adapters.base_adapter import BaseOSAdapter


class WaylandEndeavourAdapter(BaseOSAdapter):
    def __init__(self):
        self.is_wayland = bool(os.getenv("WAYLAND_DISPLAY"))
        self.has_ydotool = bool(shutil.which("ydotool"))
        self.has_wtype = bool(shutil.which("wtype"))
        self.has_wl_clipboard = bool(shutil.which("wl-copy"))

    def get_capabilities(self) -> List[str]:
        caps = ["shell", "file_io", "project_runner", "autonomous_debugger"]
        if self.is_wayland:
            caps.append("wayland_desktop")
            if self.has_wl_clipboard:
                caps.append("wayland_clipboard")
            if self.has_ydotool or self.has_wtype:
                caps.append("wayland_input_automation")
        else:
            caps.append("x11_desktop")
        return caps

    def get_gpu_info(self) -> Tuple[bool, Optional[str]]:
        # Check lspci or nvidia-smi
        if shutil.which("nvidia-smi"):
            try:
                res = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=2)
                if res.returncode == 0 and res.stdout.strip():
                    return True, res.stdout.strip().splitlines()[0]
            except Exception:
                pass

        if shutil.which("lspci"):
            try:
                res = subprocess.run(["lspci"], capture_output=True, text=True, timeout=2)
                for line in res.stdout.splitlines():
                    if "VGA" in line or "3D" in line:
                        return True, line.split(":")[-1].strip()
            except Exception:
                pass

        return False, None
