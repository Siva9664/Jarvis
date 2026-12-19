"""Node control API: token required, CORS limited to the device's own app origins."""

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from agent.jarvis_agent.node import JarvisNode, build_control_app
from model_lab.runlock import RunLock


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


def _rt_node():
    import tempfile as _t

    from intelligence.runtime import IntelligenceRuntime
    from tests.test_intelligence import FakeBackend
    from tests.test_runtime import hw

    d = Path(_t.mkdtemp())
    rt = IntelligenceRuntime(d / "intelligence", hardware=hw(),
                             backends={"ollama": FakeBackend("ollama", ["qwen3:4b"]),
                                       "gguf": FakeBackend("gguf", [])})
    node = JarvisNode(d, name="t", port=0, discovery=False, runtime=rt)
    return node, TestClient(build_control_app(node)), {"Authorization": f"Bearer {node.control_token}"}


def test_app_can_install_upgrade_and_roll_back_a_model_package():
    from tests.test_model_store import make_package

    node, client, h = _rt_node()
    node.runtime.switch_model("qwen3:4b")
    pkg = make_package(node.data_dir)
    bad = client.post("/models/install", json={"package_dir": str(node.data_dir)}, headers=h)
    assert bad.status_code == 400
    entry = client.post("/models/install", json={"package_dir": str(pkg), "quant": "Q4_K_M"}, headers=h).json()
    assert entry["status"] == "candidate"
    assert client.post("/models/upgrade", json={"model": entry["name"]}, headers=h).status_code == 409  # unmeasured
    up = client.post("/models/upgrade", json={"model": entry["name"], "force": True}, headers=h).json()
    assert up["status"] == "upgraded"
    assert any(p["name"] == entry["name"] for p in client.get("/models/discover", headers=h).json()["packages"])
    assert client.post("/models/rollback", headers=h).json()["name"] == "qwen3:4b"
    assert client.get("/models/resources", headers=h).json()["ram_total_mb"] > 0


def test_app_sees_training_progress_and_learning_conflicts(monkeypatch):
    node, client, h = _rt_node()
    lab = node.data_dir / "lab"
    run = lab / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text('{"base_model": "/m/Qwen3-0.6B", "dataset_dir": "/d/v3", "max_steps": 10}')
    (run / "metrics.jsonl").write_text('{"step": 1, "loss": 2.5}\n{"step": 2, "loss": 2.1, "val_loss": 2.3}\n')
    monkeypatch.setenv("JARVIS_LAB_DIR", str(lab))
    with RunLock(run / ".lock"):  # a live trainer holds this
        runs = client.get("/training", headers=h).json()
    assert runs[0]["state"] == "running" and runs[0]["step"] == 2 and runs[0]["progress"] == 0.2
    assert runs[0]["val_loss"] == 2.3 and len(runs[0]["curve"]) == 2
    node.runtime.learning.learn("My car service is due on 2027-03-14")
    node.runtime.learning.learn("My car service is due on 2027-05-01")
    assert len(client.get("/learning/conflicts", headers=h).json()) == 1
