import pytest

from backend.app.policy import pin
from backend.app.policy.engine import DEFAULT_POLICY, evaluate
from shared.constants import RiskLevel


def _op(name, **extra):
    return {"operation": name, "device_id": "dev1", "user_id": "user1", **extra}


def test_policy_uses_shared_risk_scale():
    assert {r.value for r in RiskLevel} == {"SAFE", "CONFIRM", "CONFIRM_PIN", "BLOCKED"}
    assert all(isinstance(r, RiskLevel) for r in DEFAULT_POLICY.values())


def test_read_info_allow():
    decision = evaluate(_op("read_info"))
    assert decision.allow is True
    assert decision.requires_approval is False
    assert decision.requires_pin is False
    assert decision.risk_level is RiskLevel.SAFE
    assert decision.policy_version == "v1.0"
    assert decision.operation_hash == evaluate(_op("read_info")).operation_hash


def test_install_package_requires_approval():
    decision = evaluate(_op("install_package", package_name="vim", version=None))
    assert decision.allow is False
    assert decision.requires_approval is True
    assert decision.requires_pin is False
    assert decision.risk_level is RiskLevel.CONFIRM


def test_file_delete_requires_pin():
    decision = evaluate(_op("file_delete", arguments={"file_path": "/tmp/x"}))
    assert decision.allow is False
    assert decision.requires_approval is True
    assert decision.requires_pin is True
    assert decision.risk_level is RiskLevel.CONFIRM_PIN


def test_disk_format_blocked():
    decision = evaluate(_op("disk_format", device_path="/dev/sda", filesystem="ext4"))
    assert decision.allow is False
    assert decision.requires_approval is False
    assert decision.risk_level is RiskLevel.BLOCKED


def test_unknown_operation_raises():
    with pytest.raises(ValueError):
        evaluate(_op("nonexistent_op"))


def test_pin_stub_fails_closed(monkeypatch):
    monkeypatch.delenv(pin.DEV_PIN_ENV, raising=False)
    assert pin.verify_pin("user1", "1234") is False
    assert pin.verify_pin("user1", "") is False


def test_pin_stub_accepts_dev_pin_from_env(monkeypatch):
    monkeypatch.setenv(pin.DEV_PIN_ENV, "2468")
    assert pin.verify_pin("user1", "2468") is True
    assert pin.verify_pin("user1", "1357") is False


def test_home_lock_and_camera_require_pin():
    for op in ("home_lock", "home_camera"):
        decision = evaluate(_op(op, arguments={"entity_id": "lock.front"}))
        assert decision.risk_level is RiskLevel.CONFIRM_PIN


def test_pin_verifier_is_pluggable():
    class Fixed:
        def verify(self, user_id, p):
            return p == "4321"

    original = pin.get_pin_verifier()
    pin.set_pin_verifier(Fixed())
    try:
        assert pin.verify_pin("user1", "4321") is True
        assert pin.verify_pin("user1", "0000") is False
    finally:
        pin.set_pin_verifier(original)
