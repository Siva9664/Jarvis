"""Hub authentication, authorization and approval-integrity regressions."""

import json
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.api import ws as ws_module
from backend.app.core.auth import create_device_token
from backend.app.core.config import get_config
from backend.app.main import app
from backend.app.policy import pin
from security.identity import DeviceIdentity
from security.pin import HashedPinVerifier, hash_pin
from shared.constants import RiskLevel
from shared.protocols import registration_message

client = TestClient(app)


def _token() -> str:
    resp = client.post("/api/auth/client-token", json={"cluster_secret": get_config().cluster_secret})
    assert resp.status_code == 200
    return resp.json()["token"]


def _auth():
    return {"Authorization": f"Bearer {_token()}"}


def _reg_payload(device_id, **extra):
    return {
        "device_id": device_id, "name": device_id, "os_name": "Linux", "os_version": "t", "arch": "x86_64",
        "ip_address": "127.0.0.1", "cpu_cores": 4, "ram_total_mb": 4096, "disk_free_gb": 5.0,
        "cluster_secret": get_config().cluster_secret, **extra,
    }


def _signed(ident: DeviceIdentity, device_id: str):
    ts = time.time()
    return {"public_key": ident.signing_key, "signed_at": ts,
            "signature": ident.sign(registration_message(device_id, ts))}


@pytest.mark.parametrize("method,path", [
    ("get", "/api/devices"), ("get", "/api/tasks"), ("post", "/api/tasks"), ("get", "/api/approvals/pending"),
    ("get", "/api/memory/facts"), ("get", "/api/models/status"), ("post", "/api/chat"),
    ("post", "/api/tasks/emergency-stop"),
])
def test_protected_endpoints_reject_anonymous_and_agent_tokens(method, path):
    kwargs = {"json": {}} if method == "post" else {}
    assert getattr(client, method)(path, **kwargs).status_code == 401
    agent = {"Authorization": f"Bearer {create_device_token('some-dev')}"}
    assert getattr(client, method)(path, headers=agent, **kwargs).status_code == 401


def test_client_token_rejects_wrong_secret():
    resp = client.post("/api/auth/client-token", json={"cluster_secret": "wrong" * 10},
                       headers={"X-Forwarded-For": "1.2.3.4"})
    assert resp.status_code in (401, 429)


def test_client_websocket_requires_client_token():
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/client") as ws:
            ws.receive_text()
    with client.websocket_connect(f"/ws/client?token={_token()}") as ws:
        assert json.loads(ws.receive_text())["type"] == "snapshot"


def test_signed_registration_binds_device_to_key():
    dev = f"sec-dev-{uuid.uuid4().hex[:6]}"
    owner, attacker = DeviceIdentity.generate(), DeviceIdentity.generate()
    assert client.post("/api/devices/register", json=_reg_payload(dev, **_signed(owner, dev))).status_code == 200
    # Same id, attacker key -> refused. Unsigned -> refused.
    assert client.post("/api/devices/register", json=_reg_payload(dev, **_signed(attacker, dev))).status_code == 401
    assert client.post("/api/devices/register", json=_reg_payload(dev)).status_code == 401
    # Replay of an old signature -> refused.
    stale = _signed(owner, dev)
    stale["signed_at"] -= 1000
    stale["signature"] = owner.sign(registration_message(dev, stale["signed_at"]))
    assert client.post("/api/devices/register", json=_reg_payload(dev, **stale)).status_code == 401
    assert client.post("/api/devices/register", json=_reg_payload(dev, **_signed(owner, dev))).status_code == 200


def test_revoked_device_cannot_register_or_connect():
    dev = f"rev-dev-{uuid.uuid4().hex[:6]}"
    token = client.post("/api/devices/register", json=_reg_payload(dev)).json()["auth_token"]
    assert client.post(f"/api/devices/{dev}/revoke", headers=_auth()).status_code == 200
    assert client.post("/api/devices/register", json=_reg_payload(dev)).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/agent?token={token}") as ws:
            ws.receive_text()


def _register_and_connect(dev):
    token = client.post("/api/devices/register", json=_reg_payload(dev)).json()["auth_token"]
    return client.websocket_connect(f"/ws/agent?token={token}")


def test_agent_cannot_report_on_another_devices_task():
    victim, attacker = f"victim-{uuid.uuid4().hex[:6]}", f"attacker-{uuid.uuid4().hex[:6]}"
    client.post("/api/devices/register", json=_reg_payload(victim))
    task_id = f"task-{uuid.uuid4().hex[:8]}"
    ws_module.db.create_task(task_id, "sess", "victim task")
    ws_module.db.update_task_status(task_id=task_id, status="EXECUTING", device_id=victim)
    with _register_and_connect(attacker) as ws:
        ws.send_text(json.dumps({"type": "task.completed", "task_id": task_id, "success": True}))
        reply = json.loads(ws.receive_text())
    assert reply["code"] == "task_not_owned"
    assert ws_module.db.get_task(task_id)["status"] == "EXECUTING"


def test_heartbeat_device_id_comes_from_token_and_bad_json_keeps_socket():
    dev, other = f"hb-{uuid.uuid4().hex[:6]}", f"hb-other-{uuid.uuid4().hex[:6]}"
    client.post("/api/devices/register", json=_reg_payload(other))
    ws_module.db.set_device_status(other, "offline")
    with _register_and_connect(dev) as ws:
        ws.send_text("{not json")
        assert json.loads(ws.receive_text())["code"] == "bad_message"
        ws.send_text(json.dumps({"type": "device.heartbeat", "device_id": other, "timestamp": time.time(),
                                 "metrics": {"cpu_percent": 1, "ram_used_mb": 1, "disk_free_gb": 1}}))
        ws.send_text("[]")  # still alive after the spoof attempt
        assert json.loads(ws.receive_text())["code"] == "bad_message"
    assert ws_module.db.get_device(other)["status"] == "offline"


def _pending_approval(risk: RiskLevel, expires_seconds=300) -> str:
    appr_id = f"appr-{uuid.uuid4().hex[:8]}"
    task_id = f"task-{uuid.uuid4().hex[:8]}"
    ws_module.db.create_task(task_id, "sess", "t")
    ws_module.db.create_approval(appr_id, task_id, "dev", "FILE_DELETE", "delete", {"path": "/tmp/x"},
                                 expires_seconds=expires_seconds, operation_hash="h", risk_level=risk.value)
    return appr_id


def test_confirm_pin_approval_requires_correct_pin(monkeypatch):
    async def accepts(device_id, response, timeout):  # a real device: tests/test_hub_approvals.py
        return {"accepted": True}
    monkeypatch.setattr(ws_module.conn_mgr, "answer_approval", accepts)
    pin.set_pin_verifier(HashedPinVerifier(hash_pin("2468")))
    try:
        headers = _auth()
        appr = _pending_approval(RiskLevel.CONFIRM_PIN)
        url = f"/api/approvals/{appr}/resolve"
        assert client.post(url, json={"approved": True}, headers=headers).status_code == 403
        assert client.post(url, json={"approved": True, "pin": "0000"}, headers=headers).status_code == 403
        assert ws_module.db.get_approval(appr)["status"] == "PENDING"
        assert client.post(url, json={"approved": True, "pin": "2468"}, headers=headers).status_code == 200
        assert ws_module.db.get_approval(appr)["status"] == "APPROVED"
        # Rejecting never needs a PIN.
        appr2 = _pending_approval(RiskLevel.CONFIRM_PIN)
        assert client.post(f"/api/approvals/{appr2}/resolve", json={"approved": False}, headers=headers).status_code == 200
    finally:
        pin.set_pin_verifier(None)


def test_expired_approval_cannot_be_approved():
    appr = _pending_approval(RiskLevel.CONFIRM, expires_seconds=-5)
    resp = client.post(f"/api/approvals/{appr}/resolve", json={"approved": True}, headers=_auth())
    assert resp.status_code == 400
    assert appr not in {a["approval_id"] for a in client.get("/api/approvals/pending", headers=_auth()).json()}


def test_emergency_stop_blocks_new_tasks_until_resume():
    headers = _auth()
    assert client.post("/api/tasks/emergency-stop", headers=headers).status_code == 200
    try:
        assert client.post("/api/tasks", json={"title": "x"}, headers=headers).status_code == 423
    finally:
        assert client.post("/api/tasks/emergency-resume", headers=headers).status_code == 200
    assert client.post("/api/tasks", json={"title": "x"}, headers=headers).status_code == 200


def test_stale_socket_disconnect_does_not_drop_new_connection():
    from backend.app.router.registry import ConnectionManager

    mgr = ConnectionManager()
    old, new = object(), object()
    mgr.active_agents["d"] = new
    assert mgr.unregister_agent_socket("d", old) is False
    assert mgr.is_agent_connected("d")
