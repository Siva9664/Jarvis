"""The hub's address, the PIN hash, limits on guessing, and no automatic approval outside the e2e script."""

import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from agent.jarvis_agent.core.client import DeviceAgentDaemon
from agent.jarvis_agent.node import JarvisNode
from backend.app.api import auth
from backend.app.core import binding
from backend.app.core.binding import BindError, BindGuard, check_bind
from backend.app.core.config import BrainConfig, ConfigError, get_config
from backend.app.main import app
from backend.app.policy import pin
from security import auto_approval
from security.auto_approval import AutoApprovalRefused, AutoApprover
from security.pin import HashedPinVerifier, PinHashError, check_pin_hash, hash_pin
from security.ratelimit import MAX_NAMES, AttemptLimiter
from tests.pins import shows_pin

ROOT = Path(__file__).resolve().parent.parent
PIN = "2468"
OLD_SCRYPT = "scrypt$16384$8$1$c2FsdHNhbHQ$aGFzaGhhc2hoYXNo"
Entry = namedtuple("Entry", "address")


@pytest.fixture(autouse=True)
def no_leftovers(monkeypatch):
    monkeypatch.delenv("JARVIS_OWNER_PIN_HASH", raising=False)
    auth.logins.succeeded("testclient")
    yield
    auth.logins.succeeded("testclient")
    pin.set_pin_verifier(None)


@pytest.fixture
def interfaces(monkeypatch):
    found = {"lo": [Entry("127.0.0.1")], "wlan0": [Entry("192.168.1.5"), Entry("100.70.0.9")],
             "tailscale0": [Entry("fd7a:115c:a1e0::5"), Entry("100.101.102.103"), Entry("fe80::1%tailscale0")]}
    monkeypatch.setattr(binding.psutil, "net_if_addrs", lambda: found)
    return found


# --- address -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("host, used", [
    ("127.0.0.1", "127.0.0.1"), ("localhost", "127.0.0.1"), ("::1", "::1"), ("tailscale", "100.101.102.103"),
    ("100.101.102.103", "100.101.102.103"), ("fd7a:115c:a1e0::5", "fd7a:115c:a1e0::5")])
def test_this_computer_and_its_tailscale_address_are_allowed(interfaces, host, used):
    assert check_bind(host) == used


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "", "192.168.1.5", "8.8.8.8", "example.com", "0", "::ffff:0.0.0.0",
                                  "100.70.0.9",  # in Tailscale's range, but from the mobile provider
                                  "100.101.102.104"])  # another device's address
def test_other_addresses_need_the_flag_and_then_log_a_warning(interfaces, caplog, host):
    with pytest.raises(BindError, match="--unsafe-bind"):
        check_bind(host)
    assert not caplog.records
    assert check_bind(host, unsafe=True) == host
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "UNSAFE BIND" in caplog.text


def test_without_tailscale_the_hub_says_so(interfaces):
    del interfaces["tailscale0"]
    with pytest.raises(BindError, match="no Tailscale address"):
        check_bind("tailscale")


def hub_process(*args, **env):
    return subprocess.Popen([sys.executable, "-m", "backend.app.main", *args], cwd=ROOT, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def free_port():
    while True:  # below the range the system hands out by itself, so nothing else takes it before it is used
        port = random.randint(20_000, 32_000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port


def test_the_real_hub_refuses_0000_and_starts_only_with_the_flag(tmp_path):
    env = {"JARVIS_HOST": "0.0.0.0", "JARVIS_DATA_DIR": str(tmp_path)}
    # Both commands import the hub and initialize SQLite. Don't race two cold starts
    # against the same fresh data directory while testing an unrelated bind rule.
    refused = hub_process(JARVIS_PORT=str(free_port()), JARVIS_UNSAFE_BIND="1", **env)
    try:
        output, _ = refused.communicate(timeout=40)
    finally:
        if refused.poll() is None:
            refused.kill()
            refused.communicate(timeout=10)
    assert refused.returncode == 1 and "Refusing to listen on '0.0.0.0'" in output and "Traceback" not in output

    port = free_port()
    started = hub_process("--unsafe-bind", JARVIS_PORT=str(port), **env)
    ready = False
    try:
        deadline = time.monotonic() + 40
        with httpx.Client(trust_env=False, timeout=2) as client:
            while started.poll() is None and time.monotonic() < deadline:
                try:
                    response = client.get(f"http://127.0.0.1:{port}/health")
                except httpx.TransportError:
                    time.sleep(0.1)
                    continue
                assert response.status_code == 200
                assert response.json()["service"] == "JARVIS Central Brain"
                ready = True
                break
    finally:
        exit_code = started.poll()
        if exit_code is None:
            started.terminate()
        try:
            output, _ = started.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            started.kill()
            output, _ = started.communicate(timeout=10)
    if not ready:
        for key, value in os.environ.items():
            if key.startswith("JARVIS_") and value:
                output = output.replace(value, "[redacted]")
        reason = f"exited with {exit_code}" if exit_code is not None else "timed out"
        pytest.fail(f"Hub {reason} before /health on port {port}. Last output:\n{output[-2000:]}")
    assert "UNSAFE BIND" in output


def test_starting_uvicorn_directly_does_not_get_around_it():
    own = next((e.address for name, entries in binding.psutil.net_if_addrs().items() for e in entries
                if e.family == socket.AF_INET and not e.address.startswith("127.")
                and not name.startswith(("tailscale", "utun"))), None)
    if own is None:
        pytest.skip("this computer has no network address besides 127.0.0.1")

    async def scenario():
        server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=0, log_level="warning"))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        try:
            async with httpx.AsyncClient() as c:
                assert (await c.get(f"http://127.0.0.1:{port}/health")).status_code == 200
                refused = await c.get(f"http://{own}:{port}/health")
                assert refused.status_code == 403 and "Tailscale" in refused.json()["detail"]
        finally:
            server.should_exit = True
            await serving
    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_websockets_on_another_address_are_closed(interfaces):
    sent, reached = [], []

    async def inner(scope, receive, send):
        reached.append(scope["server"][0])

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)
    guard = BindGuard(inner)
    for address in ("192.168.1.5", "100.101.102.103", "testserver"):
        asyncio.run(guard({"type": "websocket", "server": (address, 8000)}, receive, send))
    assert [m["type"] for m in sent] == ["websocket.close"] and reached == ["100.101.102.103", "testserver"]


# --- PIN hash ----------------------------------------------------------------------------------------------------

def test_the_pin_is_stored_only_as_an_argon2id_hash(tmp_path):
    node = JarvisNode(tmp_path / "node", name="n", discovery=False, runtime=object(), hub=False)
    assert node.set_pin("739154")
    stored = tmp_path / "node" / "pin.hash"
    assert stored.read_text().startswith("$argon2id$") and stored.stat().st_mode & 0o777 == 0o600
    assert check_pin_hash("739154", stored.read_text()) and not check_pin_hash("739155", stored.read_text())
    for file in (tmp_path / "node").rglob("*"):
        assert not file.is_file() or b"739154" not in file.read_bytes(), file
    assert hash_pin(PIN) != hash_pin(PIN)  # salted


@pytest.mark.parametrize("stored", [PIN, OLD_SCRYPT, "$argon2i$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$aGFzaA", "$argon2id$"])
def test_anything_else_in_its_place_stops_hub_and_device(tmp_path, jarvis_env, stored):
    (tmp_path / "pin.hash").write_text(stored)
    with pytest.raises(PinHashError, match="Argon2id") as on_device:
        JarvisNode(tmp_path, name="n", discovery=False, runtime=object(), hub=False)
    jarvis_env.setenv("JARVIS_OWNER_PIN_HASH", stored)
    with pytest.raises(ConfigError, match="Argon2id") as on_hub:
        BrainConfig.from_env()
    for message in (str(on_device.value), str(on_hub.value)):
        assert stored not in message  # it may be the PIN
    jarvis_env.setenv("JARVIS_OWNER_PIN_HASH", hash_pin(PIN))
    assert BrainConfig.from_env().owner_pin_hash


# --- guessing ----------------------------------------------------------------------------------------------------

def test_lockouts_double_and_end_with_a_success():
    now, locked = [0.0], []
    limiter = AttemptLimiter(60, max_failures=3, clock=lambda: now[0], on_lockout=lambda *a: locked.append(a))
    for expected in (60, 120, 240):
        assert [limiter.failed("a") for _ in range(3)] == [0, 0, expected]
        assert limiter.locked_for("a") == expected and limiter.locked_for("b") == 0
        now[0] += expected
        assert limiter.locked_for("a") == 0
    assert locked == [("a", 60), ("a", 120), ("a", 240)]
    limiter.succeeded("a")
    assert [limiter.failed("a") for _ in range(3)][-1] == 60
    for i in range(MAX_NAMES + 50):
        limiter.failed(f"made-up-{i}")
    assert len(limiter._state) == MAX_NAMES


def test_many_guesses_at_once_count_one_by_one():
    tried = []
    verifier = HashedPinVerifier(hash_pin(PIN), on_lockout=lambda *a: tried.append(a))
    with ThreadPoolExecutor(12) as pool:
        wrong = list(pool.map(lambda i: verifier.verify("owner", f"wrong{i}"), range(12)))
    assert not any(wrong) and tried == [("owner", 60)]  # 5 were checked, the other 7 met the lock
    assert not verifier.verify("owner", PIN)  # locked, even for the right one


def audit(action):
    return [e for e in auth.db.list_audits(500) if e["action"] == action]


def test_wrong_pins_lock_the_hub_for_every_client_name_and_are_audited():
    db, client = auth.db, TestClient(app)
    pin.set_pin_verifier(HashedPinVerifier(hash_pin(PIN)))
    if db.get_task("task-lock") is None:
        db.create_task("task-lock", "sess-lock", "lock test")
    db.create_approval("appr-lock", "task-lock", "dev-lock", "FILE_DELETE", "d", {}, risk_level="CONFIRM_PIN")
    before = len(audit("pin_lockout"))

    def answer(name, typed):
        token = client.post("/api/auth/client-token", json={"cluster_secret": get_config().cluster_secret,
                                                            "client_name": name}).json()["token"]
        return client.post("/api/approvals/appr-lock/resolve", json={"approved": True, "pin": typed},
                           headers={"Authorization": f"Bearer {token}"}).status_code
    assert [answer(f"client{i}", "0000") for i in range(5)] == [403] * 5
    assert answer("another-name", PIN) == 403
    assert db.get_approval("appr-lock")["status"] == "PENDING"
    entries = audit("pin_lockout")
    assert len(entries) == before + 1 and "60 s" in entries[0]["details"] and not shows_pin(entries, PIN)


def test_wrong_pins_on_a_device_lock_it_and_are_audited(tmp_path):
    node = JarvisNode(tmp_path / "node", name="n", discovery=False, runtime=object(), hub=False)
    node.set_pin(PIN)
    assert not any(node.set_pin("9999", current=f"wrong{i}") for i in range(5))
    assert not node.set_pin("9999", current=PIN) and node.allow_project(str(tmp_path), PIN) is None
    entries = node.gate.audit.entries(50)
    assert [e["outcome"] for e in entries if e["event"] == "lockout"] == ["too many wrong PINs, locked for 60 s"]
    assert len([e for e in entries if "refused" in (e["outcome"] or "")]) == 7
    assert not shows_pin(entries, PIN) and "wrong1" not in json.dumps(entries)


def test_wrong_cluster_secrets_lock_login_and_registration_together():
    client, before = TestClient(app), len(audit("login_lockout"))
    wrong = {"cluster_secret": "wrong"}
    device = {**wrong, "device_id": "d", "name": "d", "os_name": "x", "os_version": "1", "arch": "x", "ip_address": "",
              "cpu_cores": 1, "ram_total_mb": 1, "has_gpu": False, "disk_free_gb": 1, "capabilities": []}
    codes = [client.post("/api/auth/client-token", json=wrong).status_code for _ in range(3)]
    codes += [client.post("/api/devices/register", json=device).status_code for _ in range(2)]
    assert codes == [401] * 5
    right = client.post("/api/auth/client-token", json={"cluster_secret": get_config().cluster_secret})
    assert right.status_code == 429 and 0 < int(right.headers["Retry-After"]) <= 301
    assert client.post("/api/devices/register", json=device).status_code == 429
    assert len(audit("login_lockout")) == before + 1


# --- automatic approval ------------------------------------------------------------------------------------------

def start_node(folder):
    return JarvisNode(folder, name="n", discovery=False, runtime=object(), hub=False)


@pytest.mark.parametrize("name", ["JARVIS_AUTO_APPROVE", "JARVIS_AUTOAPPROVE", "JARVIS_AUTO_APPROVAL",
                                  "JARVIS_APPROVE_ALL", "JARVIS_SKIP_APPROVALS", "JARVIS_AUTO_CONFIRM"])
def test_nothing_starts_when_the_environment_enables_it(tmp_path, jarvis_env, name):
    jarvis_env.setenv(name, "1")
    with pytest.raises(AutoApprovalRefused, match=name):
        start_node(tmp_path / "node")
    assert not (tmp_path / "node").exists()
    with pytest.raises(AutoApprovalRefused, match=name):
        DeviceAgentDaemon()
    with pytest.raises(ConfigError, match=name):
        BrainConfig.from_env()
    jarvis_env.setenv(name, "false")
    start_node(tmp_path / "node")


@pytest.mark.parametrize("settings", [{"auto_approve": True}, {"autoApprove": "all"}, {"auto-approve": ["safe"]},
                                      {"policy": {"approve_all": 1}}, {"require": {"approvals_off": True}}])
def test_a_node_does_not_start_when_its_config_file_enables_it(tmp_path, settings):
    file = tmp_path / "policy.local.json"
    file.write_text(json.dumps(settings))
    with pytest.raises(AutoApprovalRefused, match="policy.local.json"):
        start_node(tmp_path)
    file.write_text(json.dumps({"raise": {}, "safe_apps": ["firefox"], "auto_approve": False}))
    start_node(tmp_path)


def test_the_node_command_stops_with_a_message(tmp_path):
    (tmp_path / "policy.local.json").write_text('{"auto_approve": true}')
    done = subprocess.run([sys.executable, "-m", "agent.jarvis_agent.node", "run", "--data-dir", str(tmp_path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=40)
    assert done.returncode == 1 and "Refusing to start" in done.stderr and "Traceback" not in done.stderr


def test_only_the_e2e_script_gets_an_auto_approver_and_only_for_temporary_nodes(tmp_path, monkeypatch):
    node = start_node(tmp_path / "node")
    with pytest.raises(AutoApprovalRefused, match="only scripts/e2e_real_model.py"):
        AutoApprover(node)
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(auto_approval.E2E_SCRIPT))
    asked = [{"approval_id": "a", "risk_level": "CONFIRM"}, {"approval_id": "b", "risk_level": "CONFIRM_PIN"}]
    decided = []
    monkeypatch.setattr(node, "pending_approvals", lambda: asked)
    monkeypatch.setattr(node, "decide", lambda *a: decided.append(a))
    approver = AutoApprover(node)
    assert approver.answer() and approver.answer() and approver.answer() is None
    assert decided == [("a", True), ("b", False)]
    assert [e["requester"] for e in node.gate.audit.entries(5) if e["event"] == "auto_approval"] == ["e2e script"]
    monkeypatch.setattr(auto_approval.tempfile, "gettempdir", lambda: str(tmp_path / "elsewhere"))
    with pytest.raises(AutoApprovalRefused, match="temporary folder"):
        AutoApprover(node)


def test_the_e2e_script_itself_still_works(tmp_path):
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run([sys.executable, "scripts/e2e_real_model.py", "--scripted", "--repeat", "1", "--out",
                           str(tmp_path / "trace.json")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr[-2000:]
    runs = json.loads((tmp_path / "trace.json").read_text())["runs"]
    assert runs and all(r["approvals"] and all(a["approved"] for a in r["approvals"]) for r in runs)


def test_a_logged_pin_is_found_but_a_time_or_hash_is_not_mistaken_for_one():
    assert shows_pin([{"detail": {"pin": "2468"}}], "2468") and shows_pin({"error": "wrong PIN 2468."}, "2468")
    assert not shows_pin([{"ts": 1797682468.33, "action_hash": "099f2468ab", "seq": 24680}], "2468")
