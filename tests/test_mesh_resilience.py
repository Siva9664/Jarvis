"""Scenarios a fleet of unattended devices meets: restarts, drop-outs, expiry, overload, conflicting edits.

Local multi-node tests: real PeerNode objects, sockets and crypto on 127.0.0.1 (one process, one machine).
"""

import asyncio
import time

import pytest

from agent.jarvis_agent.core.executor import TaskExecutor
from agent.jarvis_agent.core.ledger import TaskLedger
from intelligence.memory import HybridMemoryStore
from mesh import MeshError, PeerNode, PeerUnavailable
from mesh.selection import Need, Offer, rank
from security.approvals import sign_answer
from security.identity import DeviceIdentity
from shared.protocols import TaskStep
from tests.test_mesh import Mesh, approve_all, run

SHELL = "run_shell_command"


async def until(pred, timeout=10):
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


async def restart(m, node, tmp):
    """The same device (keys, trust, port, ledger) as a new process would come back."""
    again = PeerNode(node.identity, node.trust, host="127.0.0.1", port=node.port,
                     executor=TaskExecutor(work_dir=tmp),
                     capabilities=node.capabilities, estop_path=node.estop_path)
    await again.start()
    m.nodes.append(again)
    return again


def test_ledger_decides_what_may_run_after_a_restart(tmp_path):
    class Chan:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            import json
            self.sent.append(json.loads(raw))

    async def scenario():
        ledger = TaskLedger(tmp_path / "l.db")
        marker = tmp_path / "ran"
        msg = {"type": "task.dispatch", "tool_name": SHELL, "arguments": {"command": f"echo x >> {marker}"}}
        ledger.mark("half", "executing")
        ledger.mark("done", "completed", {"type": "task.completed", "task_id": "done", "success": True})
        ledger.mark("waiting", "accepted")
        ex, chan = TaskExecutor(work_dir=tmp_path, ledger=TaskLedger(tmp_path / "l.db")), Chan()
        await ex.handle(chan, {**msg, "task_id": "half"})
        await ex.handle(chan, {**msg, "task_id": "done"})
        assert "interrupted" in chan.sent[0]["error"] and chan.sent[1]["success"]
        assert not marker.exists() and not ex.running_tasks
        await ex.handle(chan, {**msg, "task_id": "waiting"})  # had not started: allowed, after approval
        await until(lambda: ex.pending_approvals)
        challenge = next(m for m in chan.sent if m["type"] == "approval.challenge")
        hub = DeviceIdentity.generate("hub")
        ex.hub = hub.public
        answer = sign_answer(hub, challenge["approval_id"], "waiting", challenge["action_hash"], True)
        await ex.handle(chan, {"type": "approval.answer", "response": answer.model_dump()})
        await until(lambda: ledger.get("waiting")[0] == "completed")
        assert marker.read_text() == "x\n"
    run(scenario())


def test_task_nobody_waits_for_is_not_started_when_the_device_returns(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu, connect=False)
        approve_all(phone)
        marker = tmp_path / "late"
        with pytest.raises(asyncio.TimeoutError):
            await phone.delegate(gpu.device_id, SHELL, {"command": f"touch {marker}"}, wait_timeout=0.2)
        assert not phone.delegated
        phone.dial(gpu.device_id, f"127.0.0.1:{gpu.port}")
        await phone.wait_connected(gpu.device_id)
        await asyncio.sleep(0.3)
        assert not marker.exists() and not gpu.executor.running_tasks
        # An old request that does arrive is refused by the device that would run it.
        old = phone.build_request(gpu.device_id, [TaskStep(tool=SHELL, arguments={"command": f"touch {marker}"})],
                                  lifetime=-300, task_id="old")
        await phone.send(gpu.device_id, "task.request", old.model_dump())
        await until(lambda: f"{phone.device_id}/old" in gpu.executor.completed)
        assert "expired" in gpu.executor.completed[f"{phone.device_id}/old"]["error"]
        await m.close()
    run(scenario())


def test_cancelling_a_queued_task_forgets_it(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu, connect=False)
        job = asyncio.create_task(phone.delegate(gpu.device_id, SHELL, {"command": "true"}, task_id="t1"))
        await until(lambda: "t1" in phone.delegated)
        await phone.cancel_delegated("t1")
        assert (await job)["error"] == "cancelled" and not phone.delegated and not phone.outbox.get(gpu.device_id)
        await m.close()
    run(scenario())


def test_emergency_stop_survives_a_restart_without_peers(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        gpu = await m.node("gpu")
        gpu.estop_path = tmp_path / "estop.json"
        await gpu.emergency_stop()
        await gpu.stop()
        back = await restart(m, gpu, tmp_path)
        assert back.estop_state["active"] and back.executor.emergency_stopped
        await back.emergency_stop(False)
        await back.stop()
        assert not (await restart(m, back, tmp_path)).executor.emergency_stopped
        await m.close()
    run(scenario())


def test_reasoning_goes_to_the_strongest_device_and_falls_back_when_it_fails(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        phone = await m.node("phone", executor=False)
        weak, strong = await m.node("weak", chat=lambda p, q: "weak"), await m.node("strong", chat=lambda p, q: "strong")
        weak.live_status = lambda: {"ram_available_mb": 2000, "on_ac_power": True}
        strong.live_status = lambda: {"ram_available_mb": 24000, "on_ac_power": True}
        for n in (weak, strong):
            await m.pair(phone, n)
        assert (await phone.ask_best("q"))["reply"] == "strong"

        def crash(peer, q):
            raise RuntimeError("out of memory")
        strong.chat_handler = crash
        out = await phone.ask_best("q")
        assert out["reply"] == "weak" and "out of memory" in out["skipped"][strong.device_id]
        await strong.stop()
        await until(lambda: not phone.is_connected(strong.device_id))
        assert (await phone.ask_best("q"))["reply"] == "weak"
        await weak.stop()
        await until(lambda: not phone.is_connected(weak.device_id))
        with pytest.raises(PeerUnavailable):
            await phone.ask_best("q")
        await m.close()
    run(scenario())


def test_selection_rules():
    caps = {"tools": [SHELL], "available_models": ["m"]}
    idle = Offer("idle", caps, {"ram_available_mb": 8000, "on_ac_power": True})
    busy = Offer("busy", caps, {"ram_available_mb": 9000, "on_ac_power": True, "running_tasks": 2})
    flat = Offer("flat", caps, {"ram_available_mb": 9000, "on_ac_power": False, "battery_percent": 5})
    stopped = Offer("stopped", caps, {"ram_available_mb": 9000, "estop": True})
    no_tool = Offer("none", {"tools": []}, {"ram_available_mb": 9000})
    good, refused = rank([busy, flat, stopped, no_tool, idle], Need(tool=SHELL, min_ram_mb=4000))
    assert [o.device_id for o in good] == ["idle", "busy"]
    assert "battery" in refused["flat"] and "emergency" in refused["stopped"] and "cannot run" in refused["none"]


def test_revoked_device_cannot_reconnect(tmp_path):
    async def scenario():
        m = Mesh(tmp_path)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        gpu.trust.revoke(phone.device_id)
        await gpu.disconnect(phone.device_id)
        await until(lambda: not gpu.is_connected(phone.device_id))
        await asyncio.sleep(1.0)  # the phone keeps redialling
        assert not gpu.is_connected(phone.device_id)
        with pytest.raises((MeshError, asyncio.TimeoutError)):
            await phone.ping(gpu.device_id, timeout=0.5)
        await m.close()
    run(scenario())


def test_peer_found_at_a_new_address_after_a_network_change(tmp_path):
    """Simulated network change: the device comes back on another port, as on another Wi-Fi or hotspot."""
    async def scenario():
        m = Mesh(tmp_path)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        await gpu.stop()
        await until(lambda: not phone.is_connected(gpu.device_id))
        gpu.port = 0
        moved = await restart(m, gpu, tmp_path)
        phone.dial(gpu.device_id, f"127.0.0.1:{moved.port}")  # what discovery does with a new beacon
        await phone.wait_connected(gpu.device_id, timeout=20)
        assert await phone.ping(gpu.device_id) >= 0
        await m.close()
    run(scenario(), timeout=40)


# --- memory on several devices ---------------------------------------------------------------------------

def store(tmp, name):
    return HybridMemoryStore(tmp / f"{name}.db", device_id=name)


def sync(a, b, since=0.0):
    b.apply_changes(a.export_changes(since, to_device=b.device_id), a.device_id)
    a.apply_changes(b.export_changes(since, to_device=a.device_id), b.device_id)


def test_simultaneous_edits_settle_on_one_value_and_keep_the_other_in_history(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    mid = a.add("Meeting room is 101", sync_scope="shared")
    sync(a, b)
    a.correct(mid, "Meeting room is 202")
    b.correct(mid, "Meeting room is 303")
    from contextlib import closing
    for s in (a, b):  # exactly the same moment
        with closing(s._conn()) as c, c:
            c.execute("UPDATE memories SET updated_at = 2e9 WHERE id = ?", (mid,))
    sync(a, b)
    assert a.get(mid).content == b.get(mid).content == "Meeting room is 303"
    assert "Meeting room is 202" in [h["old_content"] for h in a.history(mid)]


def test_late_record_still_reaches_a_third_device_and_edits_return_to_the_origin(tmp_path):
    a, b, c = (store(tmp_path, n) for n in "abc")
    mid = c.add("Router is in the hall", sync_scope="shared")
    time.sleep(0.01)
    cursor = time.time()  # a already synced with b up to here, before b had heard from c
    time.sleep(0.01)
    sync(c, b)
    a.apply_changes(b.export_changes(cursor, to_device="a"), "b")
    assert a.get(mid).content == "Router is in the hall"
    assert b.export_changes(0, to_device="c") == []  # no echo
    b.correct(mid, "Router is upstairs")
    assert [r["content"] for r in b.export_changes(0, to_device="c")] == ["Router is upstairs"]
