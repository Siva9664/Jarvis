"""
Test environment for JARVIS.

The hub refuses to start without strong secrets, and several modules read
config at import time, so the environment is prepared in `pytest_configure`
(before test modules are collected/imported). Secrets are random per run;
nothing secret is stored in the repo.
"""

import os
import secrets
import shutil
import tempfile

import pytest

TEST_ORIGIN = "http://localhost:3000"
_data_dir = None


def pytest_configure(config):
    global _data_dir
    _data_dir = tempfile.mkdtemp(prefix="jarvis-test-")
    os.environ["JARVIS_CLUSTER_SECRET"] = secrets.token_urlsafe(48)
    os.environ["JARVIS_JWT_SECRET"] = secrets.token_urlsafe(48)
    os.environ["JARVIS_ALLOWED_ORIGINS"] = TEST_ORIGIN
    # Keep hub DB and dev-CLI memory out of the real home directory.
    os.environ["JARVIS_DATA_DIR"] = _data_dir
    os.environ["JARVIS_AGENT_STATE_DIR"] = os.path.join(_data_dir, "agent-state")


def pytest_unconfigure(config):
    if _data_dir:
        shutil.rmtree(_data_dir, ignore_errors=True)


@pytest.fixture
def jarvis_env(monkeypatch):
    """Per-test control over hub env vars; resets the cached config around the test."""
    from backend.app.core.config import reset_config

    reset_config()
    yield monkeypatch
    monkeypatch.undo()
    reset_config()


@pytest.fixture
def cluster_secret() -> str:
    return os.environ["JARVIS_CLUSTER_SECRET"]


OWNER_USERNAME = "owner"
OWNER_PASSWORD = "correct horse battery staple"


def make_owner_client(login: bool = True):
    """TestClient over https (so the Secure cookie is sent), with the owner provisioned.

    Returns (client, csrf_token or None). State-changing calls must send
    {"X-CSRF-Token": csrf} like the dashboard does.
    """
    from fastapi.testclient import TestClient

    from backend.app.core import owner_auth
    from backend.app.main import app

    if owner_auth.get_owner() is None:
        owner_auth.set_owner_password(OWNER_USERNAME, OWNER_PASSWORD)
    owner_auth.login_limiter.reset()
    client = TestClient(app, base_url="https://testserver")
    csrf = None
    if login:
        resp = client.post("/auth/login", json={"username": OWNER_USERNAME, "password": OWNER_PASSWORD})
        assert resp.status_code == 200, resp.text
        csrf = resp.json()["csrf_token"]
    return client, csrf


@pytest.fixture
def owner_client():
    client, csrf = make_owner_client()
    client.headers["X-CSRF-Token"] = csrf
    return client


@pytest.fixture
def live_hub():
    """The hub on a real uvicorn server (one event loop, as in production)."""
    import socket
    import threading
    import time

    import uvicorn

    from backend.app.main import app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield port
    server.should_exit = True
    thread.join(timeout=10)
