"""
Central configuration settings for Jarvis.
"""

from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
import os

class Settings(BaseModel):
    # Assistant identity
    assistant_name: str = "Jarvis"
    user_name: str = "User"
    
    # LLM Settings (Ollama / Local First)
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    default_model: str = Field(default_factory=lambda: os.getenv("JARVIS_MODEL", "qwen3:4b"))
    temperature: float = 0.2
    max_tokens: int = 4096
    context_window: int = 8192
    
    # Storage & Persistence
    data_dir: Path = Field(default_factory=lambda: Path(os.getenv("JARVIS_DATA_DIR", Path.home() / ".jarvis")))
    db_name: str = "jarvis_memory.db"
    
    # Safety & Permissions
    # Levels: "strict" (always ask for side-effects), "standard" (ask for dangerous/write), "permissive"
    safety_mode: str = Field(default_factory=lambda: os.getenv("JARVIS_SAFETY_MODE", "standard"))
    require_confirmation_for_destructive: bool = True
    
    # Voice Settings
    stt_model_size: str = "base.en"  # faster-whisper size
    tts_voice: str = "en_US-lessac-medium"  # Piper voice
    voice_enabled: bool = False
    
    @property
    def db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / self.db_name

_settings_instance: Optional[Settings] = None

def get_settings() -> Settings:
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance
