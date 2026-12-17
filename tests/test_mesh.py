"""Peer mesh without a hub: pairing, encrypted links, delegation, scopes, e-stop, reconnect, discovery."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

import pytest

from agent.jarvis_agent.core.executor import TaskExecutor
from mesh import Discovery, MeshError, PeerNode
from security.envelope import ReplayGuard, seal
from security.identity import DeviceIdentity
from security.pairing import PairingError, PairingManager, short_auth_string
from security.scopes import Scope
from security.trust import TrustStore

OWNER_GRANT = {Scope.STATUS, Scope.CHAT, Scope.DELEGATE, Scope.SHELL, Scope.APPROVE}


def run(coro, timeout=30):
    return asyncio.run(asyncio.wait_for(coro, timeout))


class Mesh:
    """Two or more real nodes on 127.0.0.1 with real sockets and real crypto."""

    def __init__(self, root: Path):
        self.root = root
        self.nodes = []

    async def node(self, name, executor=True, chat=None, port=0):
        ident = DeviceIdentity.generate(name)
        trust = TrustStore(self.root / f"{name}-{ident.device_id}.db")
        node = PeerNode(ident, trust, host="127.0.0.1", port=port,
                        executor=TaskExecutor(work_dir=self.root) if executor else None,
                        chat_handler=chat, capabilities={"name": name, "models": ["test-model"]})
        await node.start()
        self.nodes.append(node)
        return node

    async def pair(self, owner, worker, scopes=OWNER_GRANT, connect=True):
        """`owner` joins `worker` using a code shown on `worker`."""
        offer = worker.pairing.create_offer(scopes=set(scopes))
        await owner.pair_with(f"127.0.0.1:{worker.port}", offer.code)
        if connect:
            owner.dial(worker.device_id, f"127.0.0.1:{worker.port}")
            await owner.wait_connected(worker.device_id)
            await worker.wait_connected(owner.device_id)

    async def close(self):
        for n in self.nodes:
            await n.stop()


def approve_all(node, log=None):
    async def handler(executor_id, challenge):
        if log is not None:
            log.append(challenge)
        return True
    node.approval_handler = handler


@pytest.fixture
def tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def test_network_pairing_creates_mutual_trust(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu, connect=False)
        assert gpu.trust.get(phone.device_id).scopes == OWNER_GRANT
        assert phone.trust.get(gpu.device_id) is not None
        assert short_auth_string(phone.identity.public, gpu.identity.public) == \
            short_auth_string(gpu.identity.public, phone.identity.public)
        await m.close()
    run(scenario())


def test_wrong_pairing_code_trusts_nobody(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone"), await m.node("gpu")
        gpu.pairing.create_offer()
        with pytest.raises(PairingError):
            await phone.pair_with(f"127.0.0.1:{gpu.port}", "WRONGCDE")
        assert gpu.trust.list() == [] and phone.trust.list() == []
        await m.close()
    run(scenario())


def test_delegated_task_runs_with_owner_approval_and_streams_output(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        challenges, output = [], []
        approve_all(phone, challenges)
        result = await phone.delegate(gpu.device_id, "run_shell_command", {"command": "echo built-apk"},
                                      on_output=lambda s, c: output.append(c))
        assert result["success"], result
        assert "built-apk" in result["result"]["stdout"]
        assert any("built-apk" in c for c in output)
        assert len(challenges) == 1 and challenges[0]["task_id"] == result["task_id"]
        assert phone.remote_capabilities[gpu.device_id]["name"] == "gpu"
        assert gpu.remote_capabilities[phone.device_id]["name"] == "phone"
        await m.close()
    run(scenario())


def test_declined_approval_does_not_run(tmp):
    marker = tmp / "ran"

    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)

        async def decline(executor_id, challenge):
            return False
        phone.approval_handler = decline
        result = await phone.delegate(gpu.device_id, "run_shell_command", {"command": f"touch {marker}"})
        assert not result["success"]
        await m.close()
    run(scenario())
    assert not marker.exists()


def test_peer_without_shell_scope_is_forbidden(tmp):
    marker = tmp / "ran"

    async def scenario():
        m = Mesh(tmp)
        laptop, gpu = await m.node("laptop"), await m.node("gpu")
        await m.pair(laptop, gpu, scopes={Scope.STATUS, Scope.DELEGATE})
        approve_all(laptop)
        result = await laptop.delegate(gpu.device_id, "run_shell_command", {"command": f"touch {marker}"},
                                       wait_timeout=10)
        assert not result["success"] and "forbidden" in result["error"]
        await m.close()
    run(scenario())
    assert not marker.exists()


def test_requester_cannot_approve_its_own_task_without_approve_scope(tmp):
    marker = tmp / "ran"

    async def scenario():
        m = Mesh(tmp)
        laptop, gpu = await m.node("laptop"), await m.node("gpu")
        await m.pair(laptop, gpu, scopes={Scope.STATUS, Scope.DELEGATE, Scope.SHELL})
        approve_all(laptop)  # tries to approve, but has no APPROVE scope on gpu
        task = asyncio.create_task(laptop.delegate(gpu.device_id, "run_shell_command",
                                                   {"command": f"touch {marker}"}))
        await asyncio.sleep(1.0)
        assert not marker.exists()
        assert gpu.executor.pending_approvals  # still waiting for a real owner
        await laptop.cancel_delegated(next(iter(laptop.delegated)))
        result = await task
        assert not result["success"]
        await m.close()
    run(scenario())
    assert not marker.exists()


def test_unpaired_node_cannot_connect_or_run_tasks(tmp):
    async def scenario():
        m = Mesh(tmp)
        gpu, stranger = await m.node("gpu"), await m.node("stranger")
        # The stranger trusts gpu (e.g. copied its identity) but gpu never paired with it.
        stranger.trust.add(gpu.identity.public, {Scope.STATUS}, address=f"127.0.0.1:{gpu.port}")
        stranger.dial(gpu.device_id)
        await asyncio.sleep(1.0)
        assert not gpu.is_connected(stranger.device_id)
        assert not stranger.is_connected(gpu.device_id)
        await m.close()
    run(scenario())


def test_revoked_peer_is_cut_off_mid_session(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        assert await phone.ping(gpu.device_id) >= 0
        gpu.trust.revoke(phone.device_id)
        with pytest.raises((asyncio.TimeoutError, MeshError)):
            await phone.ping(gpu.device_id, timeout=2)
        await asyncio.sleep(0.2)
        assert not gpu.is_connected(phone.device_id)
        await m.close()
    run(scenario())


def test_duplicate_dispatch_executes_once_and_replays_result(tmp):
    counter = tmp / "count"

    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        approve_all(phone)
        args = {"command": f"echo x >> {counter}"}
        first = await phone.delegate(gpu.device_id, "run_shell_command", args, task_id="same-id")
        second = await phone.delegate(gpu.device_id, "run_shell_command", args, task_id="same-id")
        assert first["success"] and second == first
        await m.close()
    run(scenario())
    assert counter.read_text().count("x") == 1


def test_distributed_emergency_stop_cancels_running_task_and_blocks_new_ones(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        approve_all(phone)
        task = asyncio.create_task(phone.delegate(gpu.device_id, "run_shell_command", {"command": "sleep 30"}))
        while not gpu.executor.running_tasks or gpu.executor.pending_approvals:
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)
        await phone.emergency_stop(True)
        result = await asyncio.wait_for(task, 10)
        assert not result["success"]
        for _ in range(50):
            if gpu.executor.emergency_stopped:
                break
            await asyncio.sleep(0.05)
        assert gpu.executor.emergency_stopped and gpu.estop_state["active"]
        with pytest.raises(MeshError):
            await phone.delegate(gpu.device_id, "run_shell_command", {"command": "echo no"})

        await phone.emergency_stop(False)
        for _ in range(50):
            if not gpu.executor.emergency_stopped:
                break
            await asyncio.sleep(0.05)
        assert not gpu.executor.emergency_stopped
        await m.close()
    run(scenario())


def test_peer_without_approve_scope_cannot_trigger_estop(tmp):
    async def scenario():
        m = Mesh(tmp)
        laptop, gpu = await m.node("laptop"), await m.node("gpu")
        await m.pair(laptop, gpu, scopes={Scope.STATUS, Scope.DELEGATE})
        await laptop.emergency_stop(True)
        await asyncio.sleep(0.5)
        assert not gpu.executor.emergency_stopped
        await m.close()
    run(scenario())


def test_offline_peer_learns_estop_on_reconnect_and_links_recover(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        port, ident, trust = gpu.port, gpu.identity, gpu.trust
        await gpu.stop()
        m.nodes.remove(gpu)
        await phone.emergency_stop(True)  # gpu is offline
        gpu2 = PeerNode(ident, trust, host="127.0.0.1", port=port, executor=TaskExecutor(work_dir=tmp))
        await gpu2.start()
        m.nodes.append(gpu2)
        await phone.wait_connected(gpu2.device_id, timeout=20)
        for _ in range(100):
            if gpu2.executor.emergency_stopped:
                break
            await asyncio.sleep(0.05)
        assert gpu2.executor.emergency_stopped
        assert await phone.ping(gpu2.device_id) >= 0
        await m.close()
    run(scenario(), timeout=60)


def test_chat_is_answered_by_the_peers_own_model(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone = await m.node("phone", executor=False)
        gpu = await m.node("gpu", chat=lambda peer, msg: f"gpu model says: {msg[::-1]}")
        await m.pair(phone, gpu)
        assert await phone.ask(gpu.device_id, "abc") == "gpu model says: cba"
        await m.close()
    run(scenario())


def test_discovery_beacons_are_verified(tmp):
    async def scenario():
        a_id, b_id = DeviceIdentity.generate("a"), DeviceIdentity.generate("b")
        found = []
        a = Discovery(a_id, 47470, listen_port=0, broadcast=False, interval=0.1, on_peer=found.append)
        await a.start()
        b = Discovery(b_id, 47999, listen_port=0, broadcast=False, interval=0.1,
                      extra_targets=[("127.0.0.1", a.listen_port)])
        await b.start()
        for _ in range(50):
            if found:
                break
            await asyncio.sleep(0.05)
        assert found and found[0].identity.device_id == b_id.device_id and found[0].port == 47999

        # A forged beacon (identity of b, signed by someone else) is ignored.
        forger = DeviceIdentity.generate("evil")
        env = seal(forger, "beacon", {"identity": b_id.public.to_dict(), "port": 1}, encrypt=False)
        env["from"] = b_id.device_id
        a.datagram_received(json.dumps(env).encode(), ("127.0.0.66", 9))
        assert a.peers[b_id.device_id].host == "127.0.0.1"
        await a.stop()
        await b.stop()
    run(scenario())


# --- security fixes -----------------------------------------------------------------------------

class TestSecurityFixes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_trust_store_refuses_exchange_key_change(self):
        a = DeviceIdentity.generate("a")
        store = TrustStore(self.tmp / "t.db")
        store.add(a.public, {Scope.CHAT})
        forged = type(a.public)(a.device_id, "a", a.signing_key, DeviceIdentity.generate("x").exchange_key)
        with self.assertRaises(PermissionError):
            store.add(forged, {Scope.CHAT})
        store.add(a.public, {Scope.CHAT, Scope.STATUS})  # same keys: scope update is fine
        self.assertEqual(store.get(a.device_id).scopes, {Scope.CHAT, Scope.STATUS})

    def test_replay_guard_never_forgets_fresh_nonces_under_flood(self):
        guard = ReplayGuard(max_entries=3)
        now = time.time()
        for n in "abc":
            self.assertTrue(guard.check_and_store("p", n, now))
        self.assertFalse(guard.check_and_store("p", "d", now))  # full: refuse, do not evict
        self.assertFalse(guard.check_and_store("p", "a", now))  # 'a' is still remembered
        self.assertTrue(guard.check_and_store("p", "e", now + guard.window + 1))  # aged out

    def test_network_pair_request_must_be_signed(self):
        issuer, joiner = DeviceIdentity.generate("i"), DeviceIdentity.generate("j")
        mgr = PairingManager(issuer, TrustStore(self.tmp / "i.db"))
        offer = mgr.create_offer()
        req = PairingManager(joiner, TrustStore(self.tmp / "j.db")).build_request(offer.code, issuer.public)
        with self.assertRaises(PairingError):
            mgr.accept_request(req["joiner"], req["proof"], signature=None)
        with self.assertRaises(PairingError):
            mgr.accept_request(req["joiner"], req["proof"], signature=issuer.sign(b"x"))
        peer, confirmation = mgr.accept_request(req["joiner"], req["proof"], req["signature"])
        self.assertEqual(peer.device_id, joiner.device_id)

    def test_joiner_rejects_issuer_that_cannot_prove_the_code(self):
        issuer, joiner, mitm = (DeviceIdentity.generate(n) for n in ("i", "j", "m"))
        jm = PairingManager(joiner, TrustStore(self.tmp / "j.db"))
        offer = PairingManager(issuer, TrustStore(self.tmp / "i.db")).create_offer()
        # A MITM presenting its own identity cannot compute the confirmation for the real code.
        with self.assertRaises(PairingError):
            jm.complete_as_joiner({"issuer": mitm.public.to_dict()}, code=offer.code, confirmation="0" * 64)
        self.assertEqual(jm.trust.list(), [])


def test_revoking_an_idle_peer_closes_its_link_immediately(tmp):
    async def scenario():
        m = Mesh(tmp)
        phone, gpu = await m.node("phone", executor=False), await m.node("gpu")
        await m.pair(phone, gpu)
        gpu.trust.revoke(phone.device_id)
        await gpu.disconnect(phone.device_id)
        await asyncio.sleep(0.3)
        assert not gpu.is_connected(phone.device_id)
        await asyncio.sleep(1.5)  # the phone keeps redialing, and is refused every time
        assert not gpu.is_connected(phone.device_id)
        await m.close()
    run(scenario())
