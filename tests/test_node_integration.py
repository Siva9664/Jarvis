"""Two independent node processes, no hub: pair, delegate with approval, e-stop, crash + reconnect."""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class NodeProc:
    def __init__(self, root: Path, name: str):
        self.dir = root / name
        self.name = name
        self.port, self.control = free_port(), free_port()
        self.proc = None
        self.log = root / f"{name}.log"

    def start(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "agent.jarvis_agent.node", "run", "--data-dir", str(self.dir), "--name", self.name,
             "--host", "127.0.0.1", "--port", str(self.port), "--control-port", str(self.control), "--no-discovery"],
            cwd=ROOT, env=env, stdout=open(self.log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if self.get("/status").status_code == 200:
                    return self
            except (httpx.HTTPError, OSError):
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(self.log.read_text()[-3000:])
            time.sleep(0.2)
        raise RuntimeError(f"{self.name} did not start:\n{self.log.read_text()[-3000:]}")

    @property
    def token(self):
        return (self.dir / "control.token").read_text().strip()

    def _h(self):
        return {"Authorization": f"Bearer {self.token}"}

    def get(self, path, **kw):
        return httpx.get(f"http://127.0.0.1:{self.control}{path}", headers=self._h(), timeout=30, **kw)

    def post(self, path, json=None, timeout=60):
        return httpx.post(f"http://127.0.0.1:{self.control}{path}", headers=self._h(), json=json or {},
                          timeout=timeout)

    def kill(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()


def wait_for(pred, timeout=20.0, what="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def cluster():
    with tempfile.TemporaryDirectory() as d:
        nodes = []

        def make(name):
            n = NodeProc(Path(d), name).start()
            nodes.append(n)
            return n

        yield make
        for n in nodes:
            n.kill()


def test_two_nodes_without_hub(cluster):
    import concurrent.futures as cf

    gpu, phone = cluster("gpu"), cluster("phone")
    gpu_id, phone_id = gpu.get("/status").json()["device_id"], phone.get("/status").json()["device_id"]

    # Control API refuses callers without the local token.
    assert httpx.get(f"http://127.0.0.1:{gpu.control}/status", timeout=5).status_code == 401

    # Pair: code shown on the GPU machine, typed on the phone.
    code = gpu.post("/pair/offer", {"scopes": ["status", "chat", "delegate", "shell", "approve"]}).json()["code"]
    joined = phone.post("/pair/join", {"address": f"127.0.0.1:{gpu.port}", "code": code}).json()
    assert joined["device_id"] == gpu_id
    wait_for(lambda: gpu_id in phone.get("/status").json()["peers_connected"], what="link up")
    gpu_view = {p["device_id"]: p for p in gpu.get("/peers").json()}
    assert gpu_view[phone_id]["sas"] == joined["sas"]  # both screens show the same 6 digits
    assert phone.get("/peers").json()[0]["capabilities"]["name"] == "gpu"  # capability exchange

    # Delegate a command from the phone; the GPU machine asks the owner (the phone) to approve.
    marker = gpu.dir.parent / "built.txt"
    with cf.ThreadPoolExecutor(1) as pool:
        fut = pool.submit(phone.post, "/delegate", {"device": gpu_id, "tool": "run_shell_command",
                                                    "arguments": {"command": f"echo apk-ok | tee {marker}"}}, 120)
        wait_for(lambda: phone.get("/approvals").json(), what="approval challenge")
        challenge = phone.get("/approvals").json()[0]
        assert challenge["tool_name"] == "run_shell_command" and challenge["executor"] == gpu_id
        assert phone.post(f"/approvals/{challenge['approval_id']}", {"approved": True}).status_code == 200
        result = fut.result(timeout=60).json()
    assert result["success"] and "apk-ok" in result["result"]["stdout"]
    assert marker.read_text().strip() == "apk-ok"

    # An unpaired device cannot reach the GPU machine at all.
    stranger = cluster("stranger")
    r = stranger.post("/delegate", {"device": gpu_id, "tool": "run_shell_command", "arguments": {"command": "id"}})
    assert r.status_code == 409
    assert stranger.get("/status").json()["device_id"] not in gpu.get("/status").json()["peers_connected"]

    # The GPU machine logged who approved, and its log is intact.
    log = gpu.get("/audit").json()
    assert log["first_bad_entry"] is None
    assert [e["approver"] for e in log["entries"] if e["outcome"] == "approved"] == [phone_id]

    # One command on the phone stops the GPU machine too, and says so.
    out = subprocess.run([sys.executable, "-m", "agent.jarvis_agent.node", "stop-all", "--data-dir", str(phone.dir)],
                         cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and f"{gpu_id}: stopped" in out.stdout, out
    wait_for(lambda: gpu.get("/status").json()["estop"]["active"], what="estop propagated")

    # The GPU machine crashes and comes back: the phone reconnects on its own, and the
    # stop is still in force there (persisted through the hello exchange).
    gpu.kill()
    wait_for(lambda: gpu_id not in phone.get("/status").json()["peers_connected"], what="link down")
    gpu.start()
    wait_for(lambda: gpu_id in phone.get("/status").json()["peers_connected"], timeout=40, what="reconnect")
    wait_for(lambda: gpu.get("/status").json()["estop"]["active"], what="estop after restart")

    # Lift the stop; revoke the phone on the GPU machine: the link is cut.
    phone.post("/estop", {"active": False})
    wait_for(lambda: not gpu.get("/status").json()["estop"]["active"], what="resume")
    assert gpu.post(f"/peers/{phone_id}/revoke").json()["revoked"]
    wait_for(lambda: phone_id not in gpu.get("/status").json()["peers_connected"], what="revoked link cut")


def test_power_cut_during_a_task_is_reported_and_the_task_is_not_run_twice(cluster):
    """Two real processes; the worker is killed with SIGKILL while a task is running."""
    import concurrent.futures as cf

    gpu, phone = cluster("gpu"), cluster("phone")
    gpu_id = gpu.get("/status").json()["device_id"]
    code = gpu.post("/pair/offer", {"scopes": ["status", "delegate", "shell", "approve"]}).json()["code"]
    phone.post("/pair/join", {"address": f"127.0.0.1:{gpu.port}", "code": code})
    wait_for(lambda: gpu_id in phone.get("/status").json()["peers_connected"], what="link up")
    runs = gpu.dir.parent / "runs.txt"
    with cf.ThreadPoolExecutor(1) as pool:
        fut = pool.submit(phone.post, "/delegate", {"device": gpu_id, "tool": "run_shell_command",
                                                    "arguments": {"command": f"echo x >> {runs}; sleep 3"}}, 60)
        wait_for(lambda: phone.get("/approvals").json(), what="approval challenge")
        phone.post(f"/approvals/{phone.get('/approvals').json()[0]['approval_id']}", {"approved": True})
        wait_for(runs.exists, what="task running")
        gpu.kill()
        gpu.start()
        result = fut.result(timeout=50).json()
    assert not result["success"] and "interrupted" in result["error"]
    assert runs.read_text() == "x\n"
