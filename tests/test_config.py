"""Hub config hardening: required secrets and explicit CORS origins."""

import os
import secrets
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import MIN_SECRET_LENGTH, BrainConfig, ConfigError, get_config

TEST_ORIGIN = os.environ["JARVIS_ALLOWED_ORIGINS"]
REPO_ROOT = Path(__file__).resolve().parent.parent


def _strong() -> str:
    return secrets.token_urlsafe(48)


@pytest.mark.parametrize("missing", ["JARVIS_CLUSTER_SECRET", "JARVIS_JWT_SECRET"])
def test_refuses_missing_secret(jarvis_env, missing):
    jarvis_env.delenv(missing, raising=False)
    with pytest.raises(ConfigError, match=missing):
        get_config()


@pytest.mark.parametrize("var", ["JARVIS_CLUSTER_SECRET", "JARVIS_JWT_SECRET"])
def test_refuses_short_secret(jarvis_env, var):
    jarvis_env.setenv(var, "x" * (MIN_SECRET_LENGTH - 1))
    with pytest.raises(ConfigError, match="shorter than"):
        get_config()


def test_accepts_strong_secrets(jarvis_env):
    cluster, jwt_secret = _strong(), _strong()
    jarvis_env.setenv("JARVIS_CLUSTER_SECRET", cluster)
    jarvis_env.setenv("JARVIS_JWT_SECRET", jwt_secret)
    cfg = get_config()
    assert cfg.cluster_secret == cluster
    assert cfg.jwt_secret == jwt_secret


def test_model_rejects_short_secret_directly():
    with pytest.raises(ValueError):
        BrainConfig(cluster_secret="short", jwt_secret=_strong())


def test_parses_allowed_origins(jarvis_env):
    jarvis_env.setenv("JARVIS_ALLOWED_ORIGINS", " https://hub.tailnet.ts.net/ ,http://localhost:3000,")
    assert get_config().allowed_origins == ["https://hub.tailnet.ts.net", "http://localhost:3000"]


def test_no_origins_by_default(jarvis_env):
    jarvis_env.delenv("JARVIS_ALLOWED_ORIGINS", raising=False)
    assert get_config().allowed_origins == []


def test_refuses_wildcard_origin(jarvis_env):
    jarvis_env.setenv("JARVIS_ALLOWED_ORIGINS", "*")
    with pytest.raises(ConfigError, match=r"\*"):
        get_config()


def test_cors_allows_only_configured_origin():
    from backend.app.main import app

    client = TestClient(app)
    ok = client.get("/health", headers={"Origin": TEST_ORIGIN})
    assert ok.headers.get("access-control-allow-origin") == TEST_ORIGIN
    assert ok.headers.get("access-control-allow-credentials") == "true"

    evil = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers

    preflight = client.options(
        "/api/tasks",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.status_code == 400


def _run_hub(env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "backend.app.main"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_hub_process_refuses_to_start_without_secrets(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("JARVIS_CLUSTER_SECRET", "JARVIS_JWT_SECRET")}
    env["JARVIS_DATA_DIR"] = str(tmp_path)
    proc = _run_hub(env)
    assert proc.returncode == 1
    assert "Refusing to start" in proc.stderr
    assert "JARVIS_CLUSTER_SECRET is not set" in proc.stderr
    assert "JARVIS_JWT_SECRET is not set" in proc.stderr
    # Fails before touching storage.
    assert not any(tmp_path.iterdir())


def test_hub_process_refuses_short_secret(tmp_path):
    env = dict(os.environ, JARVIS_JWT_SECRET="too-short", JARVIS_DATA_DIR=str(tmp_path))
    proc = _run_hub(env)
    assert proc.returncode == 1
    assert "JARVIS_JWT_SECRET is shorter than" in proc.stderr
