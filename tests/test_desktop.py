"""Desktop control uses a loopback UI and the actual, authenticated node."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.jarvis_agent import desktop
from agent.jarvis_agent.node import JarvisNode
from agent.jarvis_agent.voice.local import MAX_BYTES, LocalVoice


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "site"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<html><head></head><body>Test UI</body></html>")
    (root / "assets" / "app.js").write_text("console.log('UI')")
    return root


def test_desktop_serves_only_ui_before_authentication(site, tmp_path, monkeypatch):
    node = JarvisNode(tmp_path / "node", discovery=False, hub=False)
    with TestClient(desktop.desktop_app(node, site), base_url="http://127.0.0.1") as api:
        for url in ("/", "/node"):
            response = api.get(url)
            assert response.status_code == 200
            assert "jarvis-desktop" in response.text and node.control_token not in response.text
            assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        assert api.get("/assets/app.js").status_code == 200
        assert api.get("/node", headers={"host": "other.invalid"}).status_code == 400
        assert api.get("/control.token").status_code == 404
        assert api.get("/status").status_code == 401
        assert api.post("/voice/transcribe", content=b"data").status_code == 401
        api.headers["Authorization"] = f"Bearer {node.control_token}"
        assert api.get("/status").json()["device_id"] == node.identity.device_id
        assert api.post("/voice/transcribe", content=b"data").status_code == 415
        api.headers["Content-Type"] = "application/octet-stream"
        assert api.post("/voice/transcribe", content=b"abc").status_code == 400
        assert api.post("/voice/transcribe", content=b"x" * (MAX_BYTES + 4)).status_code == 413
        monkeypatch.setattr(LocalVoice, "decode", lambda self, data: "show my devices")
        assert api.post("/voice/transcribe", content=b"\x00" * 4).json() == {"text": "show my devices"}
        assert api.get("/runs").json() == []


def test_missing_build_has_setup_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="npm run build"):
        desktop.load_index(tmp_path)


def test_shortcut_is_local_and_respects_existing_entries(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "executable", "/some path/python")
    file = desktop.install_shortcut()
    assert 'Exec="/some path/python" -m agent.jarvis_agent.desktop' in file.read_text()
    assert desktop.install_shortcut() == file
    file.write_text("Some other app")
    with pytest.raises(SystemExit, match="unrelated"):
        desktop.install_shortcut()
    assert file.read_text() == "Some other app"


def test_launcher_with_a_real_node_and_built_dashboard(tmp_path):
    if not (desktop.assets() / "index.html").is_file():
        pytest.skip("Build dashboard first for desktop process smoke test")
    env = {**os.environ, "JARVIS_NODE_DIR": str(tmp_path), "JARVIS_OLLAMA_URL": "http://127.0.0.1:1"}
    cmd = [sys.executable, "-m", "agent.jarvis_agent.desktop", "--port", "0", "--control-port", "0",
           "--no-discovery", "--no-browser"]
    proc = subprocess.Popen(cmd, env=env, cwd=Path(__file__).resolve().parents[1])
    try:
        deadline = time.monotonic() + 30
        port_file = tmp_path / "control.port"
        while not port_file.is_file() or not port_file.read_text().strip():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)
        port = int(port_file.read_text())
        with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
            assert conn.getpeername()[0] == "127.0.0.1"
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as api:
            index = api.get("/node")
            assert "jarvis-desktop" in index.text and "assets/" in index.text
            assert api.get("/status").status_code == 401
            api.headers["Authorization"] = "Bearer " + (tmp_path / "control.token").read_text().strip()
            assert not api.get("/status").json()["hub"]["enabled"]
            assert api.get("/peers").json() == []
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_mobile_host_is_explicit_and_authenticated(site, tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_MOBILE_HOST", "laptop.example.ts.net")
    node = JarvisNode(tmp_path / "node", discovery=False, hub=False)
    with TestClient(desktop.desktop_app(node, site), base_url="https://laptop.example.ts.net") as api:
        assert api.get("/node").status_code == 200
        assert api.get("/status").status_code == 401
        assert api.get("/node", headers={"host": "other.example.ts.net"}).status_code == 400


@pytest.mark.parametrize("host", ["*", "*.ts.net", "https://laptop.example.ts.net", "example.com"])
def test_invalid_mobile_host_is_rejected(site, tmp_path, monkeypatch, host):
    monkeypatch.setenv("JARVIS_MOBILE_HOST", host)
    node = JarvisNode(tmp_path / "node", discovery=False, hub=False)
    with pytest.raises(ValueError, match="exact Tailscale"):
        desktop.desktop_app(node, site)
