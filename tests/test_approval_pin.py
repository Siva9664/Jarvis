"""Approving a CONFIRM_PIN action needs the PIN; CONFIRM does not."""

from fastapi.testclient import TestClient

from backend.app.api import approvals as approvals_module
from backend.app.main import app
from backend.app.policy import pin

db = approvals_module.db


def _approval(approval_id: str, risk: str) -> None:
    if db.get_task("task-pin") is None:
        db.create_task("task-pin", "sess-pin", "pin test")
    db.create_approval(approval_id, "task-pin", "dev-pin", "FILE_DELETE", "d", {}, risk_level=risk)


def _resolve(client, approval_id, **body):
    return client.post(f"/api/approvals/{approval_id}/resolve", json={"approval_id": approval_id, **body})


def test_confirm_pin_needs_pin(monkeypatch):
    monkeypatch.setenv(pin.DEV_PIN_ENV, "2468")
    client = TestClient(app)
    _approval("appr-pin-1", "CONFIRM_PIN")
    assert _resolve(client, "appr-pin-1", approved=True).status_code == 403
    assert _resolve(client, "appr-pin-1", approved=True, pin="0000").status_code == 403
    assert db.get_approval("appr-pin-1")["status"] == "PENDING"
    assert _resolve(client, "appr-pin-1", approved=True, pin="2468").status_code == 200
    assert db.get_approval("appr-pin-1")["status"] == "APPROVED"


def test_confirm_pin_can_be_rejected_without_pin(monkeypatch):
    monkeypatch.delenv(pin.DEV_PIN_ENV, raising=False)
    client = TestClient(app)
    _approval("appr-pin-2", "CONFIRM_PIN")
    assert _resolve(client, "appr-pin-2", approved=False).status_code == 200
    assert db.get_approval("appr-pin-2")["status"] == "REJECTED"


def test_confirm_needs_no_pin():
    client = TestClient(app)
    _approval("appr-pin-3", "CONFIRM")
    assert _resolve(client, "appr-pin-3", approved=True).status_code == 200
