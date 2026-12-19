"""Choose which device should do a piece of work, from what each one can do and how busy it is right now."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

LOW_BATTERY = 20


@dataclass
class Need:
    tool: Optional[str] = None  # must be dispatchable there
    chat: bool = False  # must have a local model
    min_ram_mb: int = 0  # free right now
    gpu: bool = False


@dataclass
class Offer:
    """One device: static capabilities (hello) + live status (ping reply)."""

    device_id: str
    capabilities: Dict[str, Any] = field(default_factory=dict)
    live: Dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


def unsuitable(offer: Offer, need: Need) -> Optional[str]:
    caps, live = offer.capabilities, offer.live
    if live.get("estop"):
        return "emergency stop is active there"
    if need.tool and need.tool not in (caps.get("tools") or []):
        return f"cannot run {need.tool}"
    if need.chat and not caps.get("models"):
        return "has no model"
    if need.gpu and not (caps.get("hardware") or {}).get("best_gpu_memory_mb"):
        return "has no GPU"
    ram = live.get("ram_available_mb")
    if need.min_ram_mb and (ram is None or ram < need.min_ram_mb):
        return f"has {ram} MB free, needs {need.min_ram_mb}"
    battery = live.get("battery_percent")
    if battery is not None and battery < LOW_BATTERY and live.get("on_ac_power") is False:
        return f"battery at {battery:.0f}%"
    return None


def score(offer: Offer) -> float:
    """Higher is better: free memory and GPU help, running tasks, battery operation and latency hurt."""
    live, hw = offer.live, offer.capabilities.get("hardware") or {}
    value = (live.get("ram_available_mb") or 0) / 1024
    value += 1.5 * (hw.get("best_gpu_memory_mb") or 0) / 1024
    value -= 4.0 * (live.get("running_tasks") or 0)
    if live.get("on_ac_power") is False:
        value -= 3.0
    return value - 2.0 * min(offer.latency_s, 5.0)


def rank(offers: List[Offer], need: Need) -> tuple[List[Offer], Dict[str, str]]:
    """(suitable devices, best first; why each of the others was ruled out)."""
    refused = {o.device_id: why for o in offers if (why := unsuitable(o, need))}
    good = [o for o in offers if o.device_id not in refused]
    return sorted(good, key=lambda o: (-score(o), o.device_id)), refused
