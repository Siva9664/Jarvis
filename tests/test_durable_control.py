"""Approval answers, cancellations and emergency stops reach a device that was offline, and count as done only when the
device has confirmed them."""

import asyncio
import time

from mesh import PeerNode
from mesh import protocol as P
from mesh.control import ControlLog
from security.scopes import Scope
from tests.test_mesh import OWNER_GRANT, Mesh, approve_all, run
from tests.test_mesh_resilience import until
from tests.test_transport import back_online, pair_then_offline, step

SHELL = "run_shell_command"


def only(node, what=None):
    found = [e for e in node.control.entries() if what in (None, e["what"])]
    assert len(found) == 1, found
    return found[0]


async def cut(a, b):
    """The connection drops, and nobody dials again until `a.dial`."""
    a.forget(b.device_id)
    b.forget(a.device_id)
    for node, peer in ((a, b), (b, a)):
        for link in list(node.links.get(peer.device_id, [])):
            await link.ws.close()
    await until(lambda: not a.is_connected(b.device_id) and not b.is_connected(a.device_id))


async def pair(tmp_path, **kwargs):
    m = Mesh(tmp_path)
    phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
    await m.pair(phone, gpu, **kwargs)
    return m, phone, gpu


def test_an_approval_given_while_the_device_is_offline_arrives_later(tmp_path):
    async def scenario():
        m, phone, gpu = await pair(tmp_path)
        asked, answer, questions = asyncio.Event(), asyncio.Event(), []

        async def owner(executor, challenge):
            questions.append(challenge)
            asked.set()
            await answer.wait()
            return True
        phone.approval_handler = owner
        job = asyncio.create_task(phone.delegate(gpu.device_id, SHELL, {"command": "echo ran"}))
        await asyncio.wait_for(asked.wait(), 10)
        # An answer is written down before it is sent, so the link may go at any moment.
        sending, phone.send = phone.send, None

        async def offline(*args, **kwargs):
            from mesh import PeerUnavailable
            raise PeerUnavailable("offline")
        phone.send = offline
        answer.set()
        await until(lambda: phone.control.entries())
        entry = only(phone)
        assert (entry["what"], entry["status"], entry["state"]) == ("approve", "unconfirmed", "waiting")
        assert "offline" in entry["detail"] and gpu.executor.pending_approvals
        phone.send = sending
        await cut(phone, gpu)
        phone.dial(gpu.device_id, f"127.0.0.1:{gpu.port}")
        assert (await asyncio.wait_for(job, 20))["result"]["stdout"] == "ran\n"
        await until(lambda: only(phone)["status"] == "confirmed")
        assert len(questions) == 1  # the device asked again on reconnect; the owner had already answered
        await m.close()
    run(scenario(), timeout=40)


def test_a_cancellation_for_an_offline_device_is_unconfirmed_until_it_stops_the_work(tmp_path):
    async def scenario():
        m, phone, gpu = await pair(tmp_path)
        approve_all(phone)
        told = await phone.submit(gpu.device_id, [step(f"sleep 25; touch {tmp_path}/late")])
        await until(lambda: gpu.executor.running_tasks and not gpu.executor.pending_approvals
                    and phone.control.entries() and only(phone)["status"] == "confirmed")
        await cut(phone, gpu)
        assert await phone.cancel_delegated(told["task_id"])
        assert only(phone, "cancel")["status"] == "unconfirmed" and gpu.executor.running_tasks
        phone.dial(gpu.device_id, f"127.0.0.1:{gpu.port}")
        await until(lambda: phone.queue.entries()[0]["state"] == "done", timeout=20)
        assert phone.queue.entries()[0]["result"]["error"] == "cancelled"
        assert only(phone, "cancel")["status"] == "confirmed" and only(phone, "cancel")["detail"] == "Stopped."
        assert not gpu.executor.running_tasks and not (tmp_path / "late").exists()
        await m.close()
    run(scenario(), timeout=40)


def test_a_cancelled_task_whose_first_copy_was_lost_never_runs(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        phone, gpu = await pair_then_offline(m, tmp_path)
        told = await phone.submit(gpu.device_id, [step(f"touch {tmp_path}/ran")])
        phone.delegated[told["task_id"]].sent = True  # it left this device, but never arrived
        assert await phone.cancel_delegated(told["task_id"])
        again = await back_online(m, gpu, tmp_path)
        await until(lambda: phone.queue.entries()[0]["state"] == "done", timeout=25)
        assert phone.queue.entries()[0]["result"]["error"] == "cancelled"
        assert only(phone)["detail"] == "It was not running."
        # A copy that turns up even later is refused as well.
        late = phone.build_request(gpu.device_id, [step(f"touch {tmp_path}/ran")], lifetime=60, task_id=told["task_id"])
        await phone.send(gpu.device_id, P.TASK_REQUEST, late.model_dump())
        await phone.ping(gpu.device_id)
        assert not again.executor.running_tasks and not (tmp_path / "ran").exists()
        await m.close()
    run(scenario(), timeout=40)


def test_an_emergency_stop_survives_a_restart_and_is_confirmed_by_the_offline_device(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        phone, gpu = await pair_then_offline(m, tmp_path)
        phone.control = ControlLog(tmp_path / "control.db")
        report = await phone.emergency_stop()
        assert "offline" in report["devices"][gpu.device_id]
        assert only(phone)["what"] == "emergency stop" and only(phone)["status"] == "unconfirmed"
        await phone.stop()
        m.nodes.remove(phone)

        phone2 = PeerNode(phone.identity, phone.trust, host="127.0.0.1", port=0, queue_path=tmp_path / "queue.db")
        await phone2.start()
        m.nodes.append(phone2)
        again = await back_online(m, gpu, tmp_path)
        phone2.dial(gpu.device_id)
        await until(lambda: only(phone2)["status"] == "confirmed", timeout=25)
        assert again.executor.emergency_stopped and only(phone2)["detail"] == "Stopped."
        await phone2.emergency_stop(False)
        await until(lambda: only(phone2, "lift emergency stop")["status"] == "confirmed")
        assert not again.executor.emergency_stopped
        await m.close()
    run(scenario(), timeout=40)


def test_a_device_that_does_not_accept_a_stop_from_here_says_so(tmp_path):
    async def scenario():
        m, phone, gpu = await pair(tmp_path, scopes=OWNER_GRANT - {Scope.APPROVE})
        await phone.emergency_stop()
        await until(lambda: only(phone)["status"] == "refused")
        assert "scope" in only(phone)["detail"] and not gpu.executor.emergency_stopped
        await m.close()
    run(scenario())


def test_the_same_decision_twice_is_carried_out_once(tmp_path):
    async def scenario():
        m, phone, gpu = await pair(tmp_path)
        done = []
        gpu.executor.cancel = lambda task_id: done.append(task_id) or True
        for _ in range(2):  # the confirmation of the first one was lost
            await phone.send(gpu.device_id, P.TASK_CANCEL, {"task_id": "t1", "control_id": "c1"})
        await phone.send(gpu.device_id, P.TASK_CANCEL, {"task_id": "t2"})  # a device with an older version
        await phone.ping(gpu.device_id)
        assert done == [f"{phone.device_id}/t1", f"{phone.device_id}/t2"]
        await m.close()
    run(scenario())


# --- the log ----------------------------------------------------------------------------------------------------

def soon():
    return time.time() + 60


def test_a_pin_is_never_written_to_disk(tmp_path):
    path = tmp_path / "control.db"
    log = ControlLog(path)
    log.add("gpu", P.APPROVAL_RESOLVED, {"approved": True, "pin": "482915-secret"}, "a1", soon())
    assert log.due("gpu")[0][2]["pin"] == "482915-secret"
    log.close()
    assert all(b"482915" not in f.read_bytes() for f in tmp_path.iterdir())
    assert path.stat().st_mode & 0o077 == 0
    again = ControlLog(path)  # cannot be sent without it
    assert again.due("gpu") == []
    assert again.entries()[0]["status"] == "withdrawn" and "answer again" in again.entries()[0]["detail"]


def test_stops_go_first_and_an_approval_never_follows_a_stop(tmp_path):
    log = ControlLog(tmp_path / "control.db")
    log.add("gpu", P.APPROVAL_RESOLVED, {"approved": True}, "a1", soon())
    log.add("gpu", P.TASK_CANCEL, {"task_id": "t1"}, "t1", soon())
    log.add("gpu", P.ESTOP, {"active": True}, "", soon())
    log.add("gpu", P.ESTOP, {"active": False}, "", soon())  # only the last one counts
    log.add("tv", P.ESTOP, {"active": True}, "", soon())
    assert [(t, b.get("active")) for _, t, b in log.due("gpu")] == [
        (P.ESTOP, False), (P.TASK_CANCEL, None), (P.APPROVAL_RESOLVED, None)]
    log.withdraw("the emergency stop came first", msg_type=P.APPROVAL_RESOLVED)
    assert P.APPROVAL_RESOLVED not in [t for _, t, _ in log.due("gpu")]


def test_expired_decisions_are_not_sent_and_stay_unconfirmed(tmp_path):
    log = ControlLog(tmp_path / "control.db")
    old = log.add("gpu", P.APPROVAL_RESOLVED, {"approved": True}, "a1", time.time() - 1)
    assert log.due("gpu") == []
    assert (log.entries()[0]["status"], log.entries()[0]["state"]) == ("unconfirmed", "expired")
    assert log.settle("tv", old, True, "") is None  # only the device it was for can confirm it
    assert log.settle("gpu", old, True, "Accepted.") and log.entries()[0]["status"] == "confirmed"


def test_the_node_shows_unconfirmed_decisions_with_the_name_of_the_device(tmp_path):
    from fastapi.testclient import TestClient

    from agent.jarvis_agent.node import JarvisNode, build_control_app
    from security.identity import DeviceIdentity
    from security.tls import certificate_pem

    node = JarvisNode(tmp_path / "n", name="phone", discovery=False, runtime=object(), hub=False)
    gpu = DeviceIdentity.generate("gpu")
    node.trust.add(gpu.public, {Scope.STATUS}, certificate=certificate_pem(gpu))
    api = TestClient(build_control_app(node), headers={"Authorization": f"Bearer {node.control_token}"})
    assert api.get("/control").json() == []
    api.post("/estop", json={"active": True})
    entry = api.get("/control").json()[0]
    assert (entry["device_name"], entry["what"], entry["status"]) == ("gpu", "emergency stop", "unconfirmed")
    api.post(f"/peers/{gpu.device_id}/revoke")
    assert api.get("/control").json()[0]["status"] == "withdrawn"


