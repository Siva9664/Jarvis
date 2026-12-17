"""Node control API: token required, CORS limited to the device's own app origins."""

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from agent.jarvis_agent.node import JarvisNode, build_control_app


def make():
    d = tempfile.mkdtemp()
    node = JarvisNode(Path(d), name="t", port=0, discovery=False)
    return node, TestClient(build_control_app(node))


def test_token_is_required_and_file_is_private():
    node, client = make()
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"Authorization": "Bearer nope"}).status_code == 401
    ok = client.get("/status", headers={"Authorization": f"Bearer {node.control_token}"})
    assert ok.status_code == 200 and ok.json()["device_id"] == node.identity.device_id
    assert (node.data_dir / "control.token").stat().st_mode & 0o077 == 0


def test_cors_allows_only_app_origins():
    _, client = make()
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"}
    good = client.options("/estop", headers={"Origin": "http://localhost:3000", **pre})
    assert good.headers.get("access-control-allow-origin") == "http://localhost:3000"
    evil = client.options("/estop", headers={"Origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in evil.headers


def test_bad_scope_names_are_rejected_not_widened():
    node, client = make()
    r = client.post("/pair/offer", json={"scopes": ["root"]}, headers={"Authorization": f"Bearer {node.control_token}"})
    assert r.status_code == 400
