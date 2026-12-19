"""
Central Brain (Hub) configuration.

All values come from the environment (on machines: /etc/jarvis/jarvis.env).
Secrets have no defaults: the hub refuses to start if JARVIS_CLUSTER_SECRET or
JARVIS_JWT_SECRET is missing or shorter than MIN_SECRET_LENGTH characters.
"""

import os
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from security.auto_approval import AutoApprovalRefused, refuse_if_configured
from security.pin import PinHashError, require_pin_hash

MIN_SECRET_LENGTH = 32
SECRET_ENV_VARS = ("JARVIS_CLUSTER_SECRET", "JARVIS_JWT_SECRET")


class ConfigError(RuntimeError):
    """Raised when the hub's environment is unsafe or incomplete."""


def _parse_origins(raw: str) -> List[str]:
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


class BrainConfig(BaseModel):
    # Server network. Bind to loopback unless told otherwise; on machines
    # JARVIS_HOST is 'tailscale'. Other addresses need --unsafe-bind (backend/app/core/binding.py).
    host: str = Field(default_factory=lambda: os.getenv("JARVIS_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.getenv("JARVIS_PORT", "8000")))

    # CORS: explicit origins only (comma-separated). Credentials are allowed,
    # so a wildcard is rejected.
    allowed_origins: List[str] = Field(
        default_factory=lambda: _parse_origins(os.getenv("JARVIS_ALLOWED_ORIGINS", ""))
    )

    # Cluster security (required, no defaults)
    cluster_secret: str
    jwt_secret: str
    token_expiry_hours: int = 72
    # Client (dashboard / phone) tokens are shorter-lived than agent tokens.
    client_token_expiry_hours: int = Field(default_factory=lambda: int(os.getenv("JARVIS_CLIENT_TOKEN_HOURS", "12")))
    # Argon2id hash of the owner's PIN for CONFIRM_PIN approvals (python -m security.pin).
    # Unset means CONFIRM_PIN actions can never be approved (fail closed).
    owner_pin_hash: Optional[str] = Field(default_factory=lambda: os.getenv("JARVIS_OWNER_PIN_HASH") or None)

    # Storage
    data_dir: Path = Field(default_factory=lambda: Path(os.getenv("JARVIS_DATA_DIR", Path.home() / ".jarvis_central")))
    db_name: str = "central_brain.db"

    # Ollama
    ollama_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    default_model: str = Field(default_factory=lambda: os.getenv("JARVIS_MODEL", "qwen3:4b"))
    reasoning_model: str = Field(default_factory=lambda: os.getenv("JARVIS_REASONING_MODEL", "qwen3:8b"))
    timeout_seconds: int = 180

    # Safety & permissions
    strict_approvals: bool = True
    approval_timeout_seconds: int = 300

    @field_validator("cluster_secret", "jwt_secret")
    @classmethod
    def _secret_strength(cls, v: str) -> str:
        if len(v) < MIN_SECRET_LENGTH:
            raise ValueError(f"must be at least {MIN_SECRET_LENGTH} characters")
        return v

    @field_validator("allowed_origins")
    @classmethod
    def _no_wildcard(cls, v: List[str]) -> List[str]:
        if "*" in v:
            raise ValueError("'*' is not allowed (credentials are enabled); list explicit origins")
        return v

    @property
    def db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / self.db_name

    @classmethod
    def from_env(cls) -> "BrainConfig":
        """Build config from the environment, failing loudly on unsafe values."""
        problems = []
        secrets = {}
        for var in SECRET_ENV_VARS:
            value = os.getenv(var)
            if not value:
                problems.append(f"{var} is not set")
            elif len(value) < MIN_SECRET_LENGTH:
                problems.append(f"{var} is shorter than {MIN_SECRET_LENGTH} characters")
            secrets[var] = value or ""
        if "*" in _parse_origins(os.getenv("JARVIS_ALLOWED_ORIGINS", "")):
            problems.append("JARVIS_ALLOWED_ORIGINS must not contain '*'")
        try:
            require_pin_hash(os.getenv("JARVIS_OWNER_PIN_HASH"), "JARVIS_OWNER_PIN_HASH")
            refuse_if_configured()
        except (PinHashError, AutoApprovalRefused) as exc:
            raise ConfigError(f"Refusing to start JARVIS hub: {exc}") from exc
        if problems:
            raise ConfigError(
                "Refusing to start JARVIS hub: "
                + "; ".join(problems)
                + ". Generate secrets with: python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )
        return cls(
            cluster_secret=secrets["JARVIS_CLUSTER_SECRET"],
            jwt_secret=secrets["JARVIS_JWT_SECRET"],
        )


_config_instance: Optional[BrainConfig] = None


def get_config() -> BrainConfig:
    global _config_instance
    if _config_instance is None:
        _config_instance = BrainConfig.from_env()
    return _config_instance


def reset_config() -> None:
    """Drop the cached config (tests, or after changing env)."""
    global _config_instance
    _config_instance = None
