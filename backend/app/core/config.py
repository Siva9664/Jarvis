"""
Central Brain Configuration.
"""

import os
from pathlib import Path
from pydantic import BaseModel, Field

class BrainConfig(BaseModel):
    # Server network
    host: str = Field(default_factory=lambda: os.getenv("JARVIS_HOST", "0.0.0.0"))
    port: int = Field(default_factory=lambda: int(os.getenv("JARVIS_PORT", "8000")))
    
    # Cluster Security
    cluster_secret: str = Field(default_factory=lambda: os.getenv("JARVIS_CLUSTER_SECRET", "jarvis-super-secure-cluster-secret-2026"))
    jwt_secret: str = Field(default_factory=lambda: os.getenv("JARVIS_JWT_SECRET", "jarvis-jwt-secret-key-32bytes-long!"))
    token_expiry_hours: int = 72
    
    # Storage
    data_dir: Path = Field(default_factory=lambda: Path(os.getenv("JARVIS_DATA_DIR", Path.home() / ".jarvis_central")))
    db_name: str = "central_brain.db"
    
    # Ollama
    ollama_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    default_model: str = Field(default_factory=lambda: os.getenv("JARVIS_MODEL", "qwen3:4b"))
    reasoning_model: str = Field(default_factory=lambda: os.getenv("JARVIS_REASONING_MODEL", "qwen3:8b"))
    timeout_seconds: int = 180
    
    # Safety & Permissions
    strict_approvals: bool = True
    approval_timeout_seconds: int = 300

    @property
    def db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / self.db_name

_config_instance = None

def get_config() -> BrainConfig:
    global _config_instance
    if _config_instance is None:
        _config_instance = BrainConfig()
    return _config_instance
