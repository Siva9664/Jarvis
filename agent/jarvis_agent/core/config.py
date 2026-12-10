"""
Device Agent Configuration.
"""

import os
import platform
import socket
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    brain_url: str = Field(default_factory=lambda: os.getenv("JARVIS_BRAIN_URL", "http://localhost:8000"))
    brain_ws_url: str = Field(default_factory=lambda: os.getenv("JARVIS_BRAIN_WS_URL", "ws://localhost:8000/ws/agent"))
    # No default: the agent cannot register without the hub's secret.
    cluster_secret: Optional[str] = Field(default_factory=lambda: os.getenv("JARVIS_CLUSTER_SECRET") or None)

    device_id: str = Field(default_factory=lambda: os.getenv("JARVIS_DEVICE_ID", f"{socket.gethostname().lower()}-{platform.system().lower()}"))
    device_name: str = Field(default_factory=lambda: os.getenv("JARVIS_DEVICE_NAME", f"{socket.gethostname()} ({platform.system()})"))

    heartbeat_interval_seconds: int = 10
    reconnect_delay_seconds: int = 5
    # Where the agent records processes of running tasks, so a restarted agent can still stop them.
    state_dir: Path = Field(default_factory=lambda: Path(os.getenv(
        "JARVIS_AGENT_STATE_DIR", Path.home() / ".local" / "state" / "jarvis")))
    work_dir: Path = Field(default_factory=lambda: Path(os.getenv("JARVIS_AGENT_WORK_DIR", Path.home() / "Projects")))

_agent_config = None

def get_agent_config() -> AgentConfig:
    global _agent_config
    if _agent_config is None:
        _agent_config = AgentConfig()
    return _agent_config
