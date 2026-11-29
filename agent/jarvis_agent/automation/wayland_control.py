"""
KDE Plasma / Wayland Linux Computer Automation Engine.
Uses native Wayland tools (ydotool, wtype, grim, wl-clipboard) with capability checks.
"""

import os
import shutil
import subprocess
from typing import Optional, Dict, Any

class WaylandDesktopControl:
    def __init__(self):
        self.is_wayland = bool(os.getenv("WAYLAND_DISPLAY"))
        self.has_ydotool = bool(shutil.which("ydotool"))
        self.has_wtype = bool(shutil.which("wtype"))
        self.has_grim = bool(shutil.which("grim"))
        self.has_wl_copy = bool(shutil.which("wl-copy"))

    def get_capabilities(self) -> Dict[str, bool]:
        return {
            "wayland_active": self.is_wayland,
            "ydotool_installed": self.has_ydotool,
            "wtype_installed": self.has_wtype,
            "screenshot_grim": self.has_grim,
            "clipboard_wl_copy": self.has_wl_copy,
        }

    def type_text(self, text: str) -> Dict[str, Any]:
        if not self.is_wayland:
            return {"success": False, "error": "Not running in a Wayland session."}

        if self.has_wtype:
            try:
                res = subprocess.run(["wtype", text], capture_output=True, text=True, timeout=5)
                return {"success": res.returncode == 0, "method": "wtype"}
            except Exception as e:
                return {"success": False, "error": str(e)}

        if self.has_ydotool:
            try:
                res = subprocess.run(["ydotool", "type", text], capture_output=True, text=True, timeout=5)
                return {"success": res.returncode == 0, "method": "ydotool"}
            except Exception as e:
                return {"success": False, "error": str(e)}

        return {
            "success": False,
            "error": "Wayland automation tools missing. Please install 'wtype' or 'ydotool' (e.g. 'sudo pacman -S wtype ydotool')."
        }

    def mouse_click(self, button: str = "left") -> Dict[str, Any]:
        if not self.has_ydotool:
            return {"success": False, "error": "ydotool not found for Wayland mouse emulation."}
        try:
            btn_flag = "0x110" if button == "left" else "0x111" # Linux input event code
            subprocess.run(["ydotool", "click", btn_flag], capture_output=True, text=True, timeout=3)
            return {"success": True, "button": button}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def capture_screen(self, output_path: str = "/tmp/wayland_shot.png") -> Dict[str, Any]:
        if self.has_grim:
            try:
                subprocess.run(["grim", output_path], check=True, timeout=5)
                return {"success": True, "path": output_path, "tool": "grim"}
            except Exception as e:
                return {"success": False, "error": str(e)}
        
        # Fallback to spectacle (KDE Plasma default)
        if shutil.which("spectacle"):
            try:
                subprocess.run(["spectacle", "-b", "-n", "-o", output_path], check=True, timeout=5)
                return {"success": True, "path": output_path, "tool": "spectacle"}
            except Exception as e:
                return {"success": False, "error": str(e)}

        return {"success": False, "error": "No screenshot utility found (install 'grim' or 'spectacle')."}
