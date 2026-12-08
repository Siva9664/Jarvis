"""
Ubuntu 24.04 LTS OS Adapter.
Handles CUDA / NVIDIA GPU detection (RTX 5070), heavy project compilation, and container environments.
"""

import shutil
import subprocess
from typing import List, Optional, Tuple

from agent.jarvis_agent.adapters.base_adapter import BaseOSAdapter


class UbuntuComputeAdapter(BaseOSAdapter):
    def __init__(self):
        self.has_docker = bool(shutil.which("docker"))
        self.has_nvidia_smi = bool(shutil.which("nvidia-smi"))

    def get_capabilities(self) -> List[str]:
        caps = ["shell", "file_io", "project_runner", "autonomous_debugger", "heavy_compute"]
        if self.has_nvidia_smi:
            caps.append("nvidia_gpu")
            caps.append("cuda_acceleration")
        if self.has_docker:
            caps.append("docker_container_runner")
        return caps

    def get_gpu_info(self) -> Tuple[bool, Optional[str]]:
        if self.has_nvidia_smi:
            try:
                res = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=2)
                if res.returncode == 0 and res.stdout.strip():
                    return True, res.stdout.strip().splitlines()[0]
            except Exception:
                pass
        return False, None
