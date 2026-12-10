"""End to end: real hub + real agent daemon + real processes.

Owner approves a 60-second command with a child process, presses Stop, and the
task becomes CANCELLED only after the agent has verified that the shell and its
child exited. Heartbeats report the tracked workload count.
"""

import asyncio
import json
import threading
import time

import psutil

from agent.jarvis_agent.core.client import DeviceAgentDaemon
from agent.jarvis_agent.core.config import AgentConfig
from tests.test_task_cancel import Hub, recv_type, wait_status


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _start_agent(hub: Hub, device_id: str) -> DeviceAgentDaemon:
    config = AgentConfig(
        brain_url=hub.base, brain_ws_url=f"{hub.ws_base}/ws/agent", cluster_secret=hub.cluster_secret,
        device_id=device_id, device_name=device_id, heartbeat_interval_seconds=1, reconnect_delay_seconds=1,
    )
    daemon = DeviceAgentDaemon(config=config)
    loop = asyncio.new_event_loop()
    daemon._loop = loop
    threading.Thread(target=loop.run_until_complete, args=(daemon.run(),), daemon=True).start()
    return daemon


def _workloads(dash, device_id: str, expected: int, timeout: float = 6.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = recv_type(dash, "device.telemetry", timeout=deadline - time.time())
        if msg["device_id"] == device_id and msg["metrics"]["active_workloads"] == expected:
            return
    raise AssertionError(f"active_workloads never reached {expected}")


def test_owner_stops_a_running_command_and_the_device_confirms(live_hub, cluster_secret):
    hub = Hub(live_hub, cluster_secret)
    device_id = "e2e-endeavour"
    daemon = _start_agent(hub, device_id)
    try:
        deadline = time.time() + 10
        while not any(d["device_id"] == device_id and d["ws_connected"]
                      for d in hub.http.get("/api/devices", headers=hub.owner).json()):
            assert time.time() < deadline, "agent did not connect"
            time.sleep(0.1)

        with hub.dashboard() as dash:
            task_id = hub.create_task(device_id, "sleep 60 & sleep 61; wait")["task_id"]

            # Every shell task needs the owner's approval first.
            challenge = recv_type(dash, "approval.challenge", timeout=10)
            assert challenge["task_id"] == task_id
            ok = hub.http.post(f"/api/approvals/{challenge['approval_id']}/resolve", headers=hub.owner,
                               json={"approval_id": challenge["approval_id"], "approved": True})
            assert ok.status_code == 200

            deadline = time.time() + 10
            while True:
                tracked = daemon.tracker.running.get(task_id)
                if tracked and tracked.proc and len(psutil.Process(tracked.proc.pid).children()) >= 2:
                    break
                assert time.time() < deadline, "command did not start"
                time.sleep(0.05)
            shell_pid = tracked.proc.pid
            child_pids = [c.pid for c in psutil.Process(shell_pid).children(recursive=True)]
            _workloads(dash, device_id, 1)

            started = time.time()
            assert hub.stop(task_id).json()["status"] == "CANCELLING"
            done = wait_status(hub, task_id, "CANCELLED", timeout=15)
            elapsed = time.time() - started

        assert done["cancel_outcome"] == "STOPPED"
        assert str(shell_pid) in done["cancel_detail"]
        assert all(str(pid) in done["cancel_detail"] for pid in child_pids)
        assert not _alive(shell_pid) and not any(_alive(p) for p in child_pids)
        assert elapsed < 10, elapsed
        assert task_id not in daemon.tracker.running

        events = [json.loads(e["payload"]) for e in _events(task_id)]
        assert not any(e.get("status") in ("COMPLETED", "FAILED") for e in events)
        with hub.dashboard() as dash:
            _workloads(dash, device_id, 0)
    finally:
        daemon.running = False


def _events(task_id: str):
    from backend.app.db.database import get_db

    with get_db().get_connection() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM task_events WHERE task_id = ?", (task_id,))]
