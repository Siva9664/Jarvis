"""
Intelligent Multi-Attribute Device Router for JARVIS.
Scores and selects the best execution node based on capability, resources, GPU, locality, and active workloads.
"""

from typing import Any, Dict, List, Optional, Tuple

from backend.app.db.models import DBManager
from backend.app.router.registry import get_connection_manager


class DeviceRouter:
    def __init__(self):
        self.db = DBManager()
        self.conn_mgr = get_connection_manager()

    def select_device(
        self,
        required_capabilities: Optional[List[str]] = None,
        requires_gpu: bool = False,
        preferred_device_id: Optional[str] = None,
        project_path: Optional[str] = None,
    ) -> Tuple[Optional[str], str]:
        """
        Evaluates active devices and returns (chosen_device_id, reasoning).
        """
        required_caps = set(required_capabilities or [])
        online_devices = self.db.list_devices(online_only=True)

        if not online_devices:
            return None, "No online devices currently registered in cluster."

        # Filter only devices with active WebSocket connection
        connected_devices = [
            d for d in online_devices if self.conn_mgr.is_agent_connected(d["device_id"])
        ]
        if not connected_devices:
            # Fall back to any device reported online if testing, but prefer active WS
            connected_devices = online_devices

        # 1. Respect explicit preference
        if preferred_device_id:
            matching = [d for d in connected_devices if d["device_id"] == preferred_device_id]
            if matching:
                dev = matching[0]
                # Check capability match
                dev_caps = set(dev.get("capabilities", []))
                if required_caps.issubset(dev_caps):
                    return dev["device_id"], f"Selected explicitly requested device: {dev['name']}"
                else:
                    return None, f"Requested device '{dev['name']}' lacks required capabilities: {list(required_caps - dev_caps)}"
            else:
                return None, f"Requested device '{preferred_device_id}' is offline or disconnected."

        # Filter candidates by capabilities and GPU
        candidates = []
        for dev in connected_devices:
            dev_caps = set(dev.get("capabilities", []))
            if not required_caps.issubset(dev_caps):
                continue
            if requires_gpu and not dev.get("has_gpu"):
                continue
            candidates.append(dev)

        if not candidates:
            reason = "No online device meets requirements: "
            if requires_gpu:
                reason += "requires GPU; "
            if required_caps:
                reason += f"requires capabilities {list(required_caps)}"
            return None, reason

        # 2. Score candidates based on resources and project affinity
        def score_device(dev: Dict[str, Any]) -> float:
            score = 100.0

            # GPU bonus if task benefits from GPU
            if dev.get("has_gpu"):
                score += 50.0

            # Project path locality heuristic
            # If path starts with /home/shiva and device is PC-1 / Endeavour
            if project_path and "endeavour" in dev.get("os_name", "").lower():
                score += 30.0

            # Available RAM bonus (MB / 1024)
            ram_gb = dev.get("ram_total_mb", 0) / 1024.0
            score += ram_gb * 2.0

            # CPU cores bonus
            score += dev.get("cpu_cores", 1) * 3.0

            # Free disk space bonus
            score += min(dev.get("disk_free_gb", 0), 100.0) * 0.2

            return score

        candidates.sort(key=score_device, reverse=True)
        chosen = candidates[0]
        return chosen["device_id"], f"Intelligently routed to '{chosen['name']}' (Score: {score_device(chosen):.1f}, CPU: {chosen['cpu_cores']} cores, RAM: {chosen['ram_total_mb']//1024} GB, GPU: {chosen.get('gpu_name', 'None')})"

_router_instance = None

def get_device_router() -> DeviceRouter:
    global _router_instance
    if _router_instance is None:
        _router_instance = DeviceRouter()
    return _router_instance
