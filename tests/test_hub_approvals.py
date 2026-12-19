"""Approving on the hub's dashboard: a running hub, a real device agent, and the device's own gate deciding."""

import asyncio
import contextlib
import json
import logging

import httpx
import pytest
import uvicorn

from agent.jarvis_agent.core.client import DeviceAgentDaemon
from agent.jarvis_agent.core.config import AgentConfig
from agent.jarvis_agent.core.executor import TaskExecutor
from backend.app.core.config import get_config
from backend.app.core.identity import hub_identity
from backend.app.main import app
from backend.app.policy import pin
from security.approvals import sign_answer
from security.audit import AuditLog
from security.gate import PolicyGate
from security.identity import DeviceIdentity
from security.pin import HashedPinVerifier, hash_pin
from tests.pins import shows_pin

PIN = "2468"


@contextlib.asynccontextmanager
async def running(tmp_path, device_pin=PIN):
    """(owner's client, device agent), both talking to a hub on a real port."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    address = "127.0.0.1:%d" % server.servers[0].sockets[0].getsockname()[1]
    identity = DeviceIdentity.generate("gpu-pc")
    gate = PolicyGate(audit=AuditLog(tmp_path / "audit.db"), pin_verifier=HashedPinVerifier(hash_pin(device_pin)))
    config = AgentConfig(device_id=identity.device_id, device_name="gpu-pc", work_dir=tmp_path,
                         cluster_secret=get_config().cluster_secret, brain_url=f"http://{address}",
                         brain_ws_url=f"ws://{address}/ws/agent")
    agent = DeviceAgentDaemon(config=config, identity=identity, executor=TaskExecutor(work_dir=tmp_path, gate=gate),
                              hub_keys=tmp_path / "hubs.json")
    connected = asyncio.create_task(agent.run())
    pin.set_pin_verifier(HashedPinVerifier(hash_pin(PIN)))
    try:
        async with httpx.AsyncClient(base_url=config.brain_url, timeout=15) as owner:
            token = (await owner.post("/api/auth/client-token",
                                      json={"cluster_secret": config.cluster_secret})).json()["token"]
            owner.headers["Authorization"] = f"Bearer {token}"
            await until(lambda: get_json(owner, f"/api/devices/{identity.device_id}", "ws_connected"))
            yield owner, agent
    finally:
        pin.set_pin_verifier(None)
        agent.running = False
        agent.emergency_stop()
        await asyncio.sleep(0.05)
        connected.cancel()
        server.should_exit = True
        await asyncio.gather(serving, connected, return_exceptions=True)


async def get_json(owner, path, key):
    return (await owner.get(path)).json().get(key)


async def until(check, timeout=10):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        value = check()
        value = await value if asyncio.iscoroutine(value) else value
        if value:
            return value
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.02)


async def ask(owner, agent, command):
    """Start a task; returns (task id, the pending approval as the dashboard gets it)."""
    task = (await owner.post("/api/tasks", json={"title": command, "command": command,
                                                 "target_device_id": agent.config.device_id})).json()

    async def pending():
        waiting = (await owner.get("/api/approvals/pending")).json()
        return next((a for a in waiting if a["task_id"] == task["task_id"]), None)
    return task["task_id"], await until(pending)


def resolve(owner, approval, **body):
    return owner.post(f"/api/approvals/{approval['approval_id']}/resolve", json=body)


def finished(owner, task_id):
    async def status():
        found = await get_json(owner, f"/api/tasks/{task_id}", "status")
        return found if found in ("COMPLETED", "FAILED", "CANCELLED") else None
    return until(status)


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 40))


def test_the_dashboards_yes_is_signed_and_checked_by_the_device(tmp_path):
    async def scenario():
        async with running(tmp_path) as (owner, agent):
            task, asked = await ask(owner, agent, "touch made")
            assert asked["tool_name"] == "run_shell_command" and asked["payload"]["command"] == "touch made"
            assert asked["device_id"] == agent.config.device_id and 100 < asked["expires_in_seconds"] <= 120
            assert (await resolve(owner, asked, approved=True)).status_code == 200
            assert await finished(owner, task) == "COMPLETED" and (tmp_path / "made").exists()
            approval = [e for e in agent.gate.audit.entries(task_id=task) if e["event"] == "approval"]
            assert [(e["outcome"], e["approver"]) for e in approval] == [("approved", hub_identity().device_id)]

            task, asked = await ask(owner, agent, "touch refused")
            assert (await resolve(owner, asked, approved=False)).status_code == 200
            assert await finished(owner, task) == "FAILED" and not (tmp_path / "refused").exists()
    run(scenario())


def test_the_device_checks_the_pin_itself_and_a_wrong_one_leaves_the_request_open(tmp_path):
    async def scenario():
        (tmp_path / "old").write_text("x")
        async with running(tmp_path, device_pin="1357") as (owner, agent):  # the hub knows another PIN
            task, asked = await ask(owner, agent, "rm old")
            assert asked["risk_level"] == "CONFIRM_PIN"
            assert (await resolve(owner, asked, approved=True)).status_code == 403
            refused = await resolve(owner, asked, approved=True, pin=PIN)  # right for the hub, wrong for the device
            assert refused.status_code == 409 and "PIN" in refused.json()["detail"]
            assert (tmp_path / "old").exists()
            waiting = (await owner.get("/api/approvals/pending")).json()
            assert asked["approval_id"] in [a["approval_id"] for a in waiting]

            agent.gate.pin_verifier = HashedPinVerifier(hash_pin(PIN))
            assert (await resolve(owner, asked, approved=True, pin=PIN)).status_code == 200
            assert await finished(owner, task) == "COMPLETED" and not (tmp_path / "old").exists()
            assert not shows_pin(agent.gate.audit.entries(task_id=task), PIN)
    run(scenario())


def test_a_request_that_ends_on_the_device_leaves_the_dashboard(tmp_path):
    async def scenario():
        async with running(tmp_path) as (owner, agent):
            task, asked = await ask(owner, agent, "touch x")
            agent.executor.cancel(task)

            async def gone():
                waiting = (await owner.get("/api/approvals/pending")).json()
                return asked["approval_id"] not in [a["approval_id"] for a in waiting]
            await until(gone)
            assert (await resolve(owner, asked, approved=True)).status_code == 400
            assert not (tmp_path / "x").exists()
    run(scenario())


def test_approving_for_an_unreachable_device_says_so_and_stays_open(tmp_path):
    async def scenario():
        async with running(tmp_path) as (owner, agent):
            _, asked = await ask(owner, agent, "touch x")
            agent.running = False
            from backend.app.api.approvals import conn_mgr
            await conn_mgr.disconnect_agent(agent.config.device_id)
            answer = await resolve(owner, asked, approved=True)
            assert answer.status_code == 409 and "did not answer" in answer.json()["detail"]
            waiting = (await owner.get("/api/approvals/pending")).json()
            assert asked["approval_id"] in [a["approval_id"] for a in waiting]
    run(scenario())


class Link:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    def first(self, kind):
        return next((m for m in self.sent if m["type"] == kind), None)


@pytest.mark.parametrize("forged", ["unsigned", "other key", "other action", "old message"])
def test_the_device_refuses_an_answer_the_hub_did_not_sign_for_this_action(tmp_path, forged):
    async def scenario():
        hub, link = DeviceIdentity.generate("hub"), Link()
        executor = TaskExecutor(work_dir=tmp_path, gate=PolicyGate(audit=AuditLog(tmp_path / "audit.db")))
        executor.hub = hub.public
        await executor.handle(link, {"type": "task.dispatch", "task_id": "t1", "tool_name": "run_shell_command",
                                     "arguments": {"command": "touch x"}})
        asked = await until(lambda: link.first("approval.challenge"))
        signer = DeviceIdentity.generate("hub") if forged == "other key" else hub
        answer = sign_answer(signer, asked["approval_id"], "t1",
                             "0" * 64 if forged == "other action" else asked["action_hash"], True).model_dump()
        if forged == "unsigned":
            answer["signature"] = ""
        message = {"type": "approval.answer", "response": answer}
        if forged == "old message":  # how hubs answered before
            message = {"type": "approval.resolved", "approval_id": asked["approval_id"], "approved": True,
                       "action_hash": asked["action_hash"], "pin_verified": True}
        await executor.handle(link, message)
        if forged != "old message":
            assert link.first("approval.result")["accepted"] is False
        assert executor.pending_approvals  # still waiting for a real answer
        executor.emergency_stop()
        await until(lambda: link.first("task.completed"))
        assert not (tmp_path / "x").exists() and link.first("approval.closed")["approved"] is False
    run(scenario())


def test_a_hub_with_a_changed_key_is_refused(tmp_path, caplog):
    config = AgentConfig(device_id="d", device_name="d", work_dir=tmp_path, brain_url="http://hub")
    agent = DeviceAgentDaemon(config=config, identity=DeviceIdentity.generate("d"), hub_keys=tmp_path / "hubs.json")
    first = DeviceIdentity.generate("hub")
    assert agent._known_hub(first.public.to_dict()) == agent._known_hub(first.public.to_dict())
    with pytest.raises(ValueError, match="key has changed"):
        agent._known_hub(DeviceIdentity.generate("hub").public.to_dict())
    with pytest.raises((ValueError, KeyError)):
        agent._known_hub(None)
    with caplog.at_level(logging.INFO):
        assert agent._known_hub(first.public.to_dict()).signing_key == first.signing_key


def test_the_diff_shown_is_the_one_the_approval_is_bound_to(tmp_path):
    from fastapi.testclient import TestClient

    from backend.app.api import ws
    from backend.app.core.auth import create_device_token
    from shared.protocols import DeviceRegistrationRequest

    ws.db.register_or_update_device(DeviceRegistrationRequest(
        device_id="diff-dev", name="d", os_name="Linux", os_version="t", arch="x", ip_address="127.0.0.1",
        cpu_cores=1, ram_total_mb=1, disk_free_gb=1, cluster_secret="x"))
    ws.db.create_task("diff-task", "s", "t")
    with TestClient(app).websocket_connect(f"/ws/agent?token={create_device_token('diff-dev')}") as sock:
        sock.send_text(json.dumps({
            "type": "approval.challenge", "approval_id": "appr-diff", "task_id": "diff-task", "expires_in_seconds": 60,
            "action_type": "FILE_WRITE", "tool_name": "write_project_file", "diff": "harmless",
            "payload": {"file_path": "/p/a.py", "content": "b", "diff": "-a\n+b\n"}}))
        sock.send_text("[]")
        assert json.loads(sock.receive_text())["type"] == "error"
    stored = next(a for a in ws.db.list_pending_approvals() if a["approval_id"] == "appr-diff")
    assert stored["diff"] == "-a\n+b\n" and 50 < stored["expires_in_seconds"] <= 60
