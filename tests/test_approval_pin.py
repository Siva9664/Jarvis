"""Approving a CONFIRM_PIN action needs the PIN; CONFIRM does not."""

import pytest
from fastapi.testclient import TestClient

from backend.app.api import approvals as approvals_module
from backend.app.core.config import get_config
from backend.app.main import app
from backend.app.policy import pin
from security.pin import HashedPinVerifier, hash_pin

db = approvals_module.db
client = TestClient(app)


@pytest.fixture(autouse=True)
def device(monkeypatch):
    """The asking device is connected and accepts what the hub sends (tests/test_hub_approvals.py uses a real one)."""
    async def accepts(device_id, response, timeout):
        return {"accepted": True}
    monkeypatch.setattr(approvals_module.conn_mgr, "answer_approval", accepts)


@pytest.fixture
def owner_pin():
    pin.set_pin_verifier(HashedPinVerifier(hash_pin("2468")))
    yield "2468"
    pin.set_pin_verifier(None)


def _approval(approval_id: str, risk: str) -> None:
    if db.get_task("task-pin") is None:
        db.create_task("task-pin", "sess-pin", "pin test")
    db.create_approval(approval_id, "task-pin", "dev-pin", "FILE_DELETE", "d", {}, risk_level=risk)


def _resolve(approval_id, **body):
    token = client.post("/api/auth/client-token", json={"cluster_secret": get_config().cluster_secret}).json()["token"]
    return client.post(f"/api/approvals/{approval_id}/resolve", json=body,
                       headers={"Authorization": f"Bearer {token}"})


def test_confirm_pin_needs_pin(owner_pin):
    _approval("appr-pin-1", "CONFIRM_PIN")
    assert _resolve("appr-pin-1", approved=True).status_code == 403
    assert _resolve("appr-pin-1", approved=True, pin="0000").status_code == 403
    assert db.get_approval("appr-pin-1")["status"] == "PENDING"
    assert _resolve("appr-pin-1", approved=True, pin=owner_pin).status_code == 200
    assert db.get_approval("appr-pin-1")["status"] == "APPROVED"


def test_dev_pin_environment_variable_is_not_a_backdoor(monkeypatch):
    monkeypatch.setenv("JARVIS_DEV_PIN", "1357")
    _approval("appr-pin-env", "CONFIRM_PIN")
    assert _resolve("appr-pin-env", approved=True, pin="1357").status_code == 403


def test_confirm_pin_can_be_rejected_without_pin():
    _approval("appr-pin-2", "CONFIRM_PIN")
    assert _resolve("appr-pin-2", approved=False).status_code == 200
    assert db.get_approval("appr-pin-2")["status"] == "REJECTED"


def test_confirm_needs_no_pin():
    _approval("appr-pin-3", "CONFIRM")
    assert _resolve("appr-pin-3", approved=True).status_code == 200
