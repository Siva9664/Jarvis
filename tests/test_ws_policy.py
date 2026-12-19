"""Agent WebSocket + policy engine: a bad approval.challenge must not drop the socket."""

import json

from fastapi.testclient import TestClient

from backend.app.api import ws as ws_module
from backend.app.core.auth import create_device_token
from backend.app.main import app
from backend.app.policy.mapping import (
    UnmappedActionError,
    build_operation_payload,
    operation_for,
)
from shared.constants import RiskLevel
from shared.protocols import DeviceRegistrationRequest


def _make_task(task_id: str, device_id: str) -> None:
    if ws_module.db.get_task(task_id) is None:
        ws_module.db.create_task(task_id, "sess-ws-policy", task_id)


def _register(device_id: str) -> None:
    """The hub only accepts agent sockets for registered, non-revoked devices."""
    if ws_module.db.get_device(device_id) is None:
        ws_module.db.register_or_update_device(DeviceRegistrationRequest(
            device_id=device_id, name=device_id, os_name="Linux", os_version="test", arch="x86_64",
            ip_address="127.0.0.1", cpu_cores=4, ram_total_mb=8192, disk_free_gb=10.0, cluster_secret="x",
        ))


def _agent_url(device_id: str) -> str:
    _register(device_id)
    return f"/ws/agent?token={create_device_token(device_id, role='agent')}"


def test_operation_mapping_prefers_tool_name():
    assert operation_for("SHELL_COMMAND", "run_and_fix_project") == "project_run"
    assert operation_for("FILE_WRITE", None) == "file_write"
    assert operation_for(None, "run_shell_command") == "shell_command"


def test_operation_mapping_unknown_raises():
    try:
        operation_for("NOPE", "no_such_tool")
    except UnmappedActionError:
        return
    raise AssertionError("expected UnmappedActionError")


def test_build_operation_payload_shape():
    op = build_operation_payload(
        action_type="SHELL_COMMAND",
        tool_name="run_shell_command",
        arguments={"command": "ls"},
        device_id="d1",
        user_id="agent:d1",
    )
    assert op["operation"] == "shell_command"
    assert op["arguments"] == {"command": "ls"}


def test_challenge_without_operation_keeps_socket_open():
    device_id = "ws-policy-dev"
    _make_task("task-bad-1", device_id)
    client = TestClient(app)
    with client.websocket_connect(_agent_url(device_id)) as sock:
        # Raw agent payload: no "operation" field, and an action the policy can't map.
        sock.send_text(json.dumps({
            "type": "approval.challenge",
            "approval_id": "appr-bad-1",
            "task_id": "task-bad-1",
            "action_type": "NOT_A_REAL_ACTION",
            "description": "unmappable",
            "payload": {"command": "echo hi"},
        }))
        rejected = json.loads(sock.receive_text())
        assert rejected["type"] == "approval.rejected"
        assert rejected["code"] == "policy_evaluation_failed"
        assert rejected["approval_id"] == "appr-bad-1"
        assert rejected["reason"]

        appr = ws_module.db.get_approval("appr-bad-1")
        assert appr is not None
        assert appr["status"] == "REJECTED"

        # Socket is still open: a second message is processed and answered.
        sock.send_text(json.dumps({
            "type": "approval.challenge",
            "approval_id": "appr-bad-2",
            "task_id": "task-bad-2",
            "action_type": None,
            "payload": {},
        }))
        assert json.loads(sock.receive_text())["approval_id"] == "appr-bad-2"


def test_mappable_challenge_creates_pending_approval():
    device_id = "ws-policy-dev-ok"
    _make_task("task-ok-1", device_id)
    client = TestClient(app)
    with client.websocket_connect(_agent_url(device_id)) as sock:
        sock.send_text(json.dumps({
            "type": "approval.challenge",
            "approval_id": "appr-ok-1",
            "task_id": "task-ok-1",
            "action_type": "SHELL_COMMAND",
            "tool_name": "run_shell_command",
            "description": "needs approval",
            "payload": {"command": "sudo systemctl restart nginx"},
        }))
        # Round-trip a second bad message to know the first was handled.
        sock.send_text(json.dumps({
            "type": "approval.challenge",
            "approval_id": "appr-ok-probe",
            "task_id": "t",
            "action_type": "NOPE",
        }))
        assert json.loads(sock.receive_text())["approval_id"] == "appr-ok-probe"

    appr = ws_module.db.get_approval("appr-ok-1")
    assert appr["status"] == "PENDING"
    assert appr["risk_level"] == "CONFIRM"
    assert appr["operation_hash"]
    assert appr["policy_version"] == "v2.0"


def test_blocked_challenge_is_rejected_and_socket_stays_open():
    device_id = "ws-policy-dev-blocked"
    _make_task("task-blk-1", device_id)
    client = TestClient(app)
    with client.websocket_connect(_agent_url(device_id)) as sock:
        sock.send_text(json.dumps({
            "type": "approval.challenge",
            "approval_id": "appr-blk-1",
            "task_id": "task-blk-1",
            "action_type": "ADMIN_OP",
            "tool_name": "run_shell_command",
            "payload": {"command": "ls"},
        }))
        # shell_command is CONFIRM, so this one is stored as PENDING. Round-trip a probe
        # so the server has handled it before the policy is forced to BLOCKED.
        sock.send_text(json.dumps({"type": "approval.challenge", "approval_id": "appr-blk-probe", "action_type": "NOPE"}))
        assert json.loads(sock.receive_text())["approval_id"] == "appr-blk-probe"
        from backend.app.policy import engine

        engine.DEFAULT_POLICY["shell_command"], saved = RiskLevel.BLOCKED, engine.DEFAULT_POLICY["shell_command"]
        try:
            sock.send_text(json.dumps({
                "type": "approval.challenge",
                "approval_id": "appr-blk-2",
                "task_id": "task-blk-1",
                "tool_name": "run_shell_command",
                "payload": {"command": "ls"},
            }))
            err = json.loads(sock.receive_text())
        finally:
            engine.DEFAULT_POLICY["shell_command"] = saved
        assert err["type"] == "approval.rejected"
        assert err["code"] == "policy_blocked"
    assert ws_module.db.get_approval("appr-blk-1")["status"] == "PENDING"
    assert ws_module.db.get_approval("appr-blk-2")["status"] == "REJECTED"


def test_mapped_file_delete_creates_pending_pin_approval():
    device_id = "ws-policy-dev-del"
    _make_task("task-del-1", device_id)
    client = TestClient(app)
    with client.websocket_connect(_agent_url(device_id)) as sock:
        sock.send_text(json.dumps({
            "type": "approval.challenge",
            "approval_id": "appr-del-1",
            "task_id": "task-del-1",
            "action_type": "FILE_DELETE",
            "description": "delete a file",
            "payload": {"file_path": "/tmp/old.log"},
        }))
        sock.send_text(json.dumps({"type": "approval.challenge", "approval_id": "appr-del-probe", "action_type": "NOPE"}))
        assert json.loads(sock.receive_text())["approval_id"] == "appr-del-probe"
    appr = ws_module.db.get_approval("appr-del-1")
    assert appr["status"] == "PENDING"
    assert appr["risk_level"] == "CONFIRM_PIN"
