"""Node control API: token required, CORS limited to the device's own app origins."""

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from agent.jarvis_agent.node import JarvisNode, build_control_app
from model_lab.runlock import RunLock
from planning.runner import Run
from security.identity import DeviceIdentity
from security.scopes import Scope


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


def test_app_can_install_activate_and_roll_back_a_model_of_the_owner(monkeypatch):
    from tests.test_model_store import make_package
    from tests.test_runtime import mark_checked

    monkeypatch.delenv("JARVIS_OWNER_PIN_HASH", raising=False)
    node, client, h = _rt_node()
    assert client.post("/models/switch", json={"model": "qwen3:4b"}, headers=h).status_code == 409  # not checked yet
    mark_checked(node.runtime, "ollama:qwen3:4b")
    assert client.post("/models/switch", json={"model": "qwen3:4b"}, headers=h).json()["status"] == "active"
    pkg = make_package(node.data_dir)
    bad = client.post("/models/install", json={"package_dir": str(node.data_dir)}, headers=h)
    assert bad.status_code == 400
    entry = client.post("/models/install", json={"package_dir": str(pkg), "quant": "Q4_K_M"}, headers=h).json()
    assert entry["status"] == "candidate"

    def activate(pin="8532"):
        return client.post("/models/upgrade", json={"model": entry["name"], "pin": pin, "force": True}, headers=h)

    client.post("/pin", json={"pin": "8532"}, headers=h)
    refused = activate()
    assert refused.status_code == 409 and "quick check has not been run" in refused.json()["detail"]
    monkeypatch.setattr("agent.jarvis_agent.custom_model.problems", lambda *a: [])  # its checks: tests/test_custom_model.py
    assert activate(pin="0000").status_code == 403
    assert activate().json()["status"] == "upgraded"
    log = [e for e in client.get("/audit", headers=h).json()["entries"] if e["tool"] == "activate_model"]
    assert [e["outcome"].split(":")[0] for e in log] == ["upgraded", "refused", "refused"]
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


def test_project_registration_is_separate_from_test_permissions(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_OWNER_PIN_HASH", raising=False)
    node = JarvisNode(tmp_path / "node", discovery=False, hub=False)
    api = TestClient(build_control_app(node), headers={"Authorization": f"Bearer {node.control_token}"})
    root = tmp_path / "demo"
    body = {"path": str(root)}
    assert api.post("/projects", json=body).status_code == 400
    root.mkdir()
    assert api.post("/projects", json=body).json() == {"name": "demo"}
    assert api.get("/projects").json()["demo"] == str(root)
    duplicate = tmp_path / "other" / "demo"
    duplicate.mkdir(parents=True)
    assert api.post("/projects", json={"path": str(duplicate)}).status_code == 400
    assert api.get("/projects").json()["demo"] == str(root)
    assert api.post("/pin", json={"pin": "8532"}).is_success
    assert api.post("/policy/projects", json={**body, "pin": "0000"}).status_code == 403
    assert str(root) not in api.get("/policy").json()["projects"]
    assert str(root) in api.post("/policy/projects", json={**body, "pin": "8532"}).json()["projects"]
    root.rmdir()
    assert "demo" not in api.get("/projects").json()


def test_scope_edit_replaces_grants_and_cannot_restore_revoked_device(tmp_path):
    node = JarvisNode(tmp_path, discovery=False, hub=False)
    peer = DeviceIdentity.generate("second")
    node.trust.add(peer.public, {Scope.STATUS, Scope.CHAT})
    path = f"/peers/{peer.device_id}/scopes"
    api = TestClient(build_control_app(node))
    assert api.post(path, json={"scopes": ["status"]}).status_code == 401
    api.headers["Authorization"] = f"Bearer {node.control_token}"
    assert api.post(path, json={"scopes": ["status"]}).json()["updated"]
    assert api.get("/peers").json()[0]["scopes"] == ["status"]
    assert api.post(path, json={"scopes": ["bad"]}).status_code == 400
    assert api.get("/peers").json()[0]["scopes"] == ["status"]
    node.trust.revoke(peer.device_id)
    assert not api.post(path, json={"scopes": ["chat"]}).json()["updated"]


def test_run_approval_history_is_scoped_to_one_plan(tmp_path):
    node = JarvisNode(tmp_path, discovery=False, hub=False)
    first, second = Run("test one"), Run("test two")
    for run in (first, second):
        node.assistant.store.save(run)
        node.assistant.store.asked({"task_id": run.id + "-step", "approval_id": run.id + "-decision",
                                    "tool_name": "run_project_command", "risk_level": "CONFIRM"})
    node.assistant.store.answered(first.id + "-decision", "declined")
    api = TestClient(build_control_app(node), headers={"Authorization": f"Bearer {node.control_token}"})
    history = api.get(f"/runs/{first.id}/approvals").json()
    assert len(history) == 1 and history[0]["run_id"] == first.id
    assert history[0]["decision"] == "declined" and history[0]["tool"] == "run_project_command"
    assert api.get(f"/runs/{second.id}/approvals").json()[0]["decision"] is None


def test_project_rules_need_the_pin_and_are_kept():
    from agent.jarvis_agent.coding.sandbox import Rules

    node, client = make()
    h = {"Authorization": f"Bearer {node.control_token}"}
    project = Path(tempfile.mkdtemp()) / "shop"
    project.mkdir()
    (project / "app.py").write_text("")
    name = client.post("/projects", json={"path": str(project)}, headers=h).json()["name"]
    assert client.post("/pin", json={"pin": "482915"}, headers=h).status_code == 200
    body = {"network_in_tests": True, "memory_mb": 2048}

    assert client.put(f"/projects/{name}/rules", json={**body, "pin": "000000"}, headers=h).status_code == 403
    assert node.executor.project_rules(project) == Rules()
    assert client.put(f"/projects/{name}/rules", json={**body, "memory_mb": 5, "pin": "482915"}, headers=h).status_code == 400
    assert client.put("/projects/unknown/rules", json={**body, "pin": "482915"}, headers=h).status_code == 400
    assert client.put(f"/projects/{name}/rules", json={**body, "pin": "482915"}, headers=h).status_code == 200
    assert node.executor.project_rules(project) == Rules(True, 2048)
    assert client.get("/projects/rules", headers=h).json()["projects"][name] == body

    again = JarvisNode(node.data_dir, name="t", port=0, discovery=False)
    assert again.project_rules(project) == Rules(True, 2048)
    (node.data_dir / "project_rules.json").write_text("{broken")
    assert again.project_rules(project) == Rules()
    outcomes = [e["outcome"] for e in node.gate.audit.entries() if e["tool"] == "project_rules"]
    assert sorted(outcomes) == ["changed", "refused: PIN missing, wrong or locked"]
