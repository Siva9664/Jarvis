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
    os.environ["XDG_CACHE_HOME"] = os.path.join(_data_dir, "cache")  # fix worktrees
    # Deterministic, offline tests: no embedding model (hashing embeddings are used).
    os.environ["JARVIS_EMBED_MODEL"] = ""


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
