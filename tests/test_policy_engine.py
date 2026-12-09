import pytest

from backend.app.policy.engine import evaluate


def test_read_info_allow():
    payload = {
        "operation": "read_info",
        "device_id": "dev1",
        "user_id": "user1",
    }
    decision = evaluate(payload)
    assert decision.allow is True
    assert decision.requires_approval is False
    assert decision.risk_level.value == "LEVEL_1"
    assert decision.policy_version == "v1.0"
    decision2 = evaluate(payload)
    assert decision.operation_hash == decision2.operation_hash

def test_install_package_requires_approval():
    payload = {
        "operation": "install_package",
        "device_id": "dev2",
        "user_id": "user2",
        "package_name": "vim",
        "version": None,
    }
    decision = evaluate(payload)
    assert decision.allow is False
    assert decision.requires_approval is True
    assert decision.risk_level.value == "LEVEL_2"

def test_unknown_operation_raises():
    payload = {
        "operation": "nonexistent_op",
        "device_id": "dev3",
        "user_id": "user3",
    }
    with pytest.raises(ValueError):
        evaluate(payload)
