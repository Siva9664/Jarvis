"""Hub-side per-task Stop: persisted request, device confirmation and failure handling.

Runs against a real uvicorn server with real WebSocket clients standing in for the
device agent and the dashboard (one event loop, as in production).
"""

import json
import time
import uuid

import httpx
import pytest
from websockets.sync.client import connect

from backend.app.core import owner_auth
from backend.app.db.models import DBManager
from tests.conftest import OWNER_PASSWORD, OWNER_USERNAME, TEST_ORIGIN

db = DBManager()


class Hub:
    def __init__(self, port: int, cluster_secret: str):
        self.base = f"http://127.0.0.1:{port}"
        self.ws_base = f"ws://127.0.0.1:{port}"
        self.cluster_secret = cluster_secret
        owner_auth.login_limiter.reset()
        if owner_auth.get_owner() is None:
            owner_auth.set_owner_password(OWNER_USERNAME, OWNER_PASSWORD)
        self.http = httpx.Client(base_url=self.base, headers={"origin": TEST_ORIGIN}, timeout=15)
        login = self.http.post("/auth/login", json={"username": OWNER_USERNAME, "password": OWNER_PASSWORD})
        assert login.status_code == 200
        cookie = f"{owner_auth.SESSION_COOKIE}={login.cookies[owner_auth.SESSION_COOKIE]}"
        self.owner = {"cookie": cookie, "X-CSRF-Token": login.json()["csrf_token"]}

    def register(self, device_id: str) -> dict:
        reg = self.http.post("/api/devices/register", json={
            "device_id": device_id, "name": device_id, "os_name": "EndeavourOS", "os_version": "rolling",
            "arch": "x86_64", "ip_address": "100.64.0.5", "cpu_cores": 4, "ram_total_mb": 8192,
            "disk_free_gb": 20.0, "capabilities": ["shell"], "cluster_secret": self.cluster_secret,
        })
        assert reg.status_code == 200
        return {"Authorization": f"Bearer {reg.json()['auth_token']}"}

    def agent(self, headers: dict):
        return connect(f"{self.ws_base}/ws/agent", additional_headers=headers)

    def dashboard(self):
        return connect(f"{self.ws_base}/ws/client", additional_headers={"cookie": self.owner["cookie"],
                                                                          "origin": TEST_ORIGIN})

    def create_task(self, device_id: str, command: str = "sleep 60") -> dict:
        resp = self.http.post("/api/tasks", headers=self.owner, json={
            "title": f"test {command}", "command": command, "target_device_id": device_id,
        })
        assert resp.status_code == 200, resp.text
        return resp.json()

    def stop(self, task_id: str, headers=None) -> httpx.Response:
        return self.http.post(f"/api/tasks/{task_id}/cancel", headers=self.owner if headers is None else headers)

    def task(self, task_id: str) -> dict:
        return self.http.get(f"/api/tasks/{task_id}", headers=self.owner).json()


def recv_type(sock, msg_type: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise AssertionError(f"no {msg_type} within {timeout}s")
        msg = json.loads(sock.recv(timeout=remaining))
        if msg.get("type") == msg_type:
            return msg


def assert_no(sock, msg_type: str, wait: float = 0.7) -> None:
    deadline = time.time() + wait
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return
        try:
            msg = json.loads(sock.recv(timeout=remaining))
        except TimeoutError:
            return
        assert msg.get("type") != msg_type, msg


def wait_status(hub: Hub, task_id: str, status: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        task = hub.task(task_id)
        if task["status"] == status:
            return task
        time.sleep(0.05)
    raise AssertionError(f"{task_id} is {hub.task(task_id)['status']}, expected {status}")


def ack(sock, task_id: str, outcome: str = "STOPPED", **extra) -> None:
    sock.send(json.dumps({"type": "task.cancel_ack", "task_id": task_id, "outcome": outcome, **extra}))


@pytest.fixture
def hub(live_hub, cluster_secret):
    return Hub(live_hub, cluster_secret)


def _device() -> str:
    return f"dev-{uuid.uuid4().hex[:6]}"


# --- Normal path ------------------------------------------------------------

def test_stop_is_confirmed_by_the_device(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent, hub.dashboard() as dash:
        task = hub.create_task(device)
        task_id = task["task_id"]
        assert recv_type(agent, "task.dispatch")["task_id"] == task_id
        assert hub.task(task_id)["status"] == "EXECUTING"

        resp = hub.stop(task_id)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "CANCELLING" and body["cancel_requested_at"]
        cancel = recv_type(agent, "task.cancel")
        assert cancel["task_id"] == task_id and cancel["cancel_id"]
        # Not "Stopped" until the device confirms.
        time.sleep(0.3)
        assert hub.task(task_id)["status"] == "CANCELLING"

        ack(agent, task_id, "STOPPED", cancel_id=cancel["cancel_id"], pids=[4242, 4243],
            detail="Stopped on request; shell exited with -15.")
        done = wait_status(hub, task_id, "CANCELLED")
        assert done["cancel_outcome"] == "STOPPED"
        assert "4242" in done["cancel_detail"] and done["completed_at"]
        updates = [recv_type(dash, "task.updated")["task"]["status"] for _ in range(3)]
        assert updates[-1] == "CANCELLED"


def test_stop_requires_owner_session_and_csrf(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        assert hub.stop(task_id, headers={"cookie": hub.owner["cookie"]}).status_code == 403  # no CSRF
        assert hub.stop(task_id, headers={}).status_code == 401
        agent_token = hub.register(device)
        assert hub.stop(task_id, headers=agent_token).status_code == 401
        assert hub.task(task_id)["status"] == "EXECUTING"
        assert_no(agent, "task.cancel")
    assert hub.stop("task-missing").status_code == 404


def test_repeated_stop_requests_are_idempotent(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        first = hub.stop(task_id).json()
        recv_type(agent, "task.cancel")
        second = hub.stop(task_id).json()
        assert second["status"] == "CANCELLING"
        assert second["cancel_requested_at"] == first["cancel_requested_at"]  # first request time kept
        assert_no(agent, "task.cancel")  # no second stop sent while one is pending
        ack(agent, task_id)
        wait_status(hub, task_id, "CANCELLED")
        ack(agent, task_id)  # duplicate ack
        again = hub.stop(task_id).json()
        assert again["status"] == "CANCELLED"
        assert_no(agent, "task.cancel")


# --- Races and wrong senders --------------------------------------------------

def test_completion_before_stop_takes_effect_keeps_real_result(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device, "echo hi")["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        agent.send(json.dumps({"type": "task.completed", "task_id": task_id, "success": True,
                               "result": {"stdout": "hi", "exit_code": 0}}))
        done = wait_status(hub, task_id, "COMPLETED")
        assert done["result"]["stdout"] == "hi" and done["cancel_outcome"] == "ALREADY_FINISHED"
        # The device's late answer to the stop must not overwrite the real result.
        ack(agent, task_id, "ALREADY_FINISHED", success=True, result={"stdout": "hi"})
        ack(agent, task_id, "STOPPED")
        time.sleep(0.3)
        assert hub.task(task_id)["status"] == "COMPLETED"


def test_already_finished_ack_carries_the_result(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device, "false")["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        ack(agent, task_id, "ALREADY_FINISHED", success=False, result={"exit_code": 1}, error="exit 1")
        done = wait_status(hub, task_id, "FAILED")
        assert done["result"] == {"exit_code": 1}


def test_late_completion_after_confirmed_stop_is_ignored(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        ack(agent, task_id)
        wait_status(hub, task_id, "CANCELLED")
        agent.send(json.dumps({"type": "task.completed", "task_id": task_id, "success": True, "result": {}}))
        time.sleep(0.3)
        assert hub.task(task_id)["status"] == "CANCELLED"


def test_ack_from_another_device_is_rejected(hub):
    owner_dev, other_dev = _device(), _device()
    with hub.agent(hub.register(owner_dev)) as agent, hub.agent(hub.register(other_dev)) as intruder:
        task_id = hub.create_task(owner_dev)["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        ack(intruder, task_id)
        intruder.send(json.dumps({"type": "task.completed", "task_id": task_id, "success": True, "result": {}}))
        time.sleep(0.4)
        assert hub.task(task_id)["status"] == "CANCELLING"
        audits = [a for a in db.list_audits(limit=200)
                  if a["device_id"] == other_dev and a["result"] == "rejected_wrong_device"]
        assert {a["action"] for a in audits} == {"task.cancel_ack", "task.completed"}
        ack(agent, task_id)
        wait_status(hub, task_id, "CANCELLED")


def test_unsolicited_stop_ack_is_ignored(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        ack(agent, task_id)  # nobody asked to stop it
        time.sleep(0.3)
        assert hub.task(task_id)["status"] == "EXECUTING"


def test_runner_that_cannot_be_interrupted_is_reported(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        ack(agent, task_id, "CANNOT_INTERRUPT", detail="This runner cannot be interrupted safely.")
        task = wait_status(hub, task_id, "CANCEL_UNCONFIRMED")
        assert task["cancel_outcome"] == "CANNOT_INTERRUPT" and "cannot be interrupted" in task["cancel_detail"]
        # It then reports its real result.
        agent.send(json.dumps({"type": "task.completed", "task_id": task_id, "success": True, "result": {"ok": 1}}))
        wait_status(hub, task_id, "COMPLETED")


# --- Approval -----------------------------------------------------------------

def test_stop_during_approval_rejects_it_and_blocks_a_late_approval(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent, hub.dashboard() as dash:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        approval_id = f"appr-{task_id[-6:]}"
        challenge = {"type": "approval.challenge", "approval_id": approval_id, "task_id": task_id,
                     "action_type": "SHELL_COMMAND", "tool_name": "run_shell_command",
                     "description": "run sleep", "payload": {"command": "sleep 60"}}
        agent.send(json.dumps(challenge))
        recv_type(dash, "approval.challenge")
        wait_status(hub, task_id, "WAITING_FOR_APPROVAL")

        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        resolved = recv_type(dash, "approval.resolved")
        assert resolved["approval_id"] == approval_id and resolved["approved"] is False
        assert db.get_approval(approval_id)["status"] == "REJECTED"

        late = hub.http.post(f"/api/approvals/{approval_id}/resolve", headers=hub.owner,
                             json={"approval_id": approval_id, "approved": True})
        assert late.status_code == 409
        assert_no(agent, "approval.resolved")
        # A fresh challenge for the stopped task is refused too.
        agent.send(json.dumps({**challenge, "approval_id": approval_id + "b"}))
        assert recv_type(agent, "error")["code"] == "task_cancelled"

        ack(agent, task_id, detail="Stopped while waiting for approval; nothing was executed.")
        assert wait_status(hub, task_id, "CANCELLED")["cancel_detail"].startswith("Stopped while waiting")


def test_approved_task_goes_back_to_executing(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        approval_id = f"appr-{task_id[-6:]}"
        agent.send(json.dumps({"type": "approval.challenge", "approval_id": approval_id, "task_id": task_id,
                               "action_type": "SHELL_COMMAND", "tool_name": "run_shell_command",
                               "payload": {"command": "sleep 60"}}))
        wait_status(hub, task_id, "WAITING_FOR_APPROVAL")
        ok = hub.http.post(f"/api/approvals/{approval_id}/resolve", headers=hub.owner,
                           json={"approval_id": approval_id, "approved": True})
        assert ok.status_code == 200
        assert recv_type(agent, "approval.resolved")["approved"] is True
        wait_status(hub, task_id, "EXECUTING")


# --- Offline, lost contact and reconnect ----------------------------------------

def test_offline_device_gives_stop_unconfirmed_then_reconnect_confirms(hub):
    device = _device()
    headers = hub.register(device)
    with hub.agent(headers) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
    time.sleep(0.3)  # hub notices the disconnect

    body = hub.stop(task_id).json()
    assert body["status"] == "CANCEL_UNCONFIRMED"
    assert "not connected" in body["cancel_detail"]

    with hub.agent(headers) as agent:
        cancel = recv_type(agent, "task.cancel")  # re-sent on reconnect...
        assert cancel["task_id"] == task_id
        assert_no(agent, "task.dispatch")          # ...and never re-run
        wait_status(hub, task_id, "CANCELLING")
        ack(agent, task_id, pids=[999])
        wait_status(hub, task_id, "CANCELLED")


def test_lost_contact_while_stopping_becomes_unconfirmed(hub):
    device = _device()
    headers = hub.register(device)
    with hub.agent(headers) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
    task = wait_status(hub, task_id, "CANCEL_UNCONFIRMED")
    assert "Lost contact" in task["cancel_detail"]
    # The owner can retry; while offline it stays unconfirmed (never claims "Stopped").
    assert hub.stop(task_id).json()["status"] == "CANCEL_UNCONFIRMED"
    with hub.agent(headers) as agent:
        recv_type(agent, "task.cancel")
        ack(agent, task_id, "NOT_RUNNING", detail="This device has no record of the task.")
        task = wait_status(hub, task_id, "CANCELLED")
        assert task["cancel_outcome"] == "NOT_RUNNING"


def test_no_confirmation_in_time_becomes_unconfirmed(hub):
    import asyncio

    from backend.app.services.task_service import TaskService

    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device)["task_id"]
        recv_type(agent, "task.dispatch")
        hub.stop(task_id)
        recv_type(agent, "task.cancel")
        asyncio.run(TaskService().sweep_unconfirmed_cancels(timeout_seconds=0))
        task = hub.task(task_id)
        assert task["status"] == "CANCEL_UNCONFIRMED" and "did not confirm" in task["cancel_detail"]
        ack(agent, task_id)  # a late confirmation still settles it truthfully
        wait_status(hub, task_id, "CANCELLED")


def test_task_that_never_reached_a_device_stops_at_once(hub):
    resp = hub.http.post("/api/tasks", headers=hub.owner, json={
        "title": "nowhere", "command": "sleep 60", "target_device_id": "no-such-device"})
    task = resp.json()
    assert task["status"] == "WAITING_FOR_DEVICE"
    stopped = hub.stop(task["task_id"]).json()
    assert stopped["status"] == "CANCELLED" and stopped["cancel_outcome"] == "NOT_RUNNING"


def test_terminal_tasks_keep_their_status(hub):
    device = _device()
    with hub.agent(hub.register(device)) as agent:
        task_id = hub.create_task(device, "true")["task_id"]
        recv_type(agent, "task.dispatch")
        agent.send(json.dumps({"type": "task.completed", "task_id": task_id, "success": True, "result": {}}))
        wait_status(hub, task_id, "COMPLETED")
        assert hub.stop(task_id).json()["status"] == "COMPLETED"
        assert_no(agent, "task.cancel")

