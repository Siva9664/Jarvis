"""A plan continues after its device was killed or lost the connection, and never repeats a step on its own."""

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import pytest

from agent.jarvis_agent.assistant import again_or_stop
from agent.jarvis_agent.core.ledger import KEEP_ROWS, TaskLedger
from mesh import MeshError
from planning import IntentRouter, PlanRunner
from planning.journal import AGAIN, STOP, PlanStore, Recorded
from planning.runner import Run, Unreachable
from security.gate import NOT_ANSWERED
from tests.test_assistant import BROKEN, FIXED, OWNER, code, environment, node, pair, project  # noqa: F401
from tests.test_hub_approvals import until
from tests.test_hub_hardening import free_port
from tests.test_mesh import run
from tests.test_planning import FakeWorld
from tests.test_workspace import git

ROOT = Path(__file__).resolve().parent.parent


# --- a crash at every point of a plan -----------------------------------------------------------------------------

class Killed(BaseException):
    """The process ends here: nothing after this point happens, no cleanup either."""


class DyingStore(PlanStore):
    """Dies at the n-th write about a step: before the step is noted, or after it ran but before its result is."""
    writes, die_at, dead = 0, None, False

    def _tick(self):
        self.writes += 1
        if self.dead or self.writes == self.die_at:
            self.dead = True
            raise Killed

    def begin(self, *args, **kwargs):
        self._tick()
        super().begin(*args, **kwargs)
        self._tick()

    def done(self, *args, **kwargs):
        self._tick()
        super().done(*args, **kwargs)
        self._tick()

    def save(self, run):
        if not self.dead:
            super().save(run)


class Devices(FakeWorld):
    """The fake project of test_planning on a device that remembers what it did, as real devices do."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ledger, self.texts, self.online_now, self.forgets, self.apps = {}, 0, True, False, set()
        self.known_for = 10_000.0

    def reachable(self, device_id):
        return self.online_now

    def name_of(self, device_id):
        return device_id

    def classify(self, text):
        return None

    def app_started(self, device_id, done):
        pass

    async def offers(self, settle=False):
        return await super().offers()

    async def remember(self, text, unless_known=False):
        return await super().remember(text)

    async def submit(self, *args, task_id=None, **kwargs):
        return await super().submit(*args, **kwargs)

    async def generate(self, opt, messages, think=None, **limits):
        self.texts += 1
        return "```python\n" + FIXED + "```"

    async def execute(self, device_id, tool, arguments, *, task_id, **kwargs):
        if task_id in self.ledger:
            return dict(self.ledger[task_id])
        done = await super().execute(device_id, tool, arguments, task_id=task_id, **kwargs)
        if tool == "run_project_command" and arguments["purpose"] == "run":
            done = {"success": True, "result": {"running": True, "pid": 7, "command": "python3 app.py"}}
            self.apps.add(task_id)
        self.ledger[task_id] = dict(done, task_id=task_id)
        return dict(self.ledger[task_id])

    async def step_state(self, device_id, task_id):
        if task_id in self.ledger and self.forgets:
            return {"state": "executing"}
        if task_id in self.ledger:
            return {"state": "completed", "completion": self.ledger[task_id], "app_running": task_id in self.apps}
        return {"state": "unknown", "known_for": self.known_for}


async def carry_out(world, store, plan, answer=None):
    """Run a plan as the assistant does. `answer` is the owner's reply to "shall I run it again?"."""
    asked = []
    recorded = Recorded(world, store, plan)
    task = asyncio.ensure_future(PlanRunner(recorded, IntentRouter(recorded.classify), recorded.changed)
                                 .handle(plan.text, plan))
    while not task.done():
        await asyncio.wait([task], timeout=0.002)
        if plan.asked_at:
            asked.append(plan.reply)
            assert plan.state == "needs_input" and plan.choices == [AGAIN, STOP]
            assert answer is not None, plan.reply
            recorded.answer(answer)
            await asyncio.sleep(0)
    task.result()
    return asked


def again(store, run_id):
    """What the assistant does at the next start."""
    (old, _), = [r for r in store.runs(finished=False) if r[0].id == run_id]
    return Run(old.text, id=old.id, steps=old.steps, resumed=old.resumed + 1, started_at=old.started_at)


def crash_and_continue(folder, text, die_at, answer=None, forgets=False):
    world, plan = Devices(), Run(text)
    store = DyingStore(folder / f"plans-{die_at}.db")
    store.die_at = die_at
    store.save(plan)
    with pytest.raises(Killed):
        asyncio.run(carry_out(world, store, plan))
    store.close()
    world.logged = [e for e in world.logged if e[0] != "plan_result"]  # a killed process writes no last line
    world.forgets = forgets  # the device restarted as well and cannot say how the last step ended
    store = PlanStore(folder / f"plans-{die_at}.db")
    plan = again(store, plan.id)
    asked = asyncio.run(carry_out(world, store, plan, answer))
    store.close()
    return world, plan, asked


TEXT = "fix the failing tests in app-a and run the application"


def undisturbed(folder):
    world, plan = Devices(), Run(TEXT)
    store = DyingStore(folder / "whole.db")
    store.save(plan)
    asyncio.run(carry_out(world, store, plan))
    assert plan.state == "done", plan.reply
    return world, plan, store.writes


def shape(plan):
    return [(s["name"], s["status"], s.get("attempt")) for s in plan.steps]


def test_a_crash_at_any_point_gives_the_same_result_and_repeats_nothing(tmp_path):
    whole, expected, writes = undisturbed(tmp_path)
    assert writes > 50
    for die_at in range(1, writes + 1):
        world, plan, asked = crash_and_continue(tmp_path, TEXT, die_at)
        assert (plan.state, plan.reply, shape(plan)) == ("done", expected.reply, shape(expected)), die_at
        assert world.calls == whole.calls and not asked, die_at  # every step once, in the same order
        assert world.texts <= whole.texts + 1  # only text whose answer was lost is written again
        logged = [e for e, _ in world.logged]
        assert logged.count("plan") <= 2 and logged.count("plan_result") == 1


@pytest.mark.parametrize("answer", [True, False])
def test_a_step_that_may_have_run_is_repeated_only_if_the_owner_agrees(tmp_path, answer):
    whole, expected, writes = undisturbed(tmp_path)
    questions = 0
    for die_at in range(1, writes + 1):
        world, plan, asked = crash_and_continue(tmp_path, TEXT, die_at, answer, forgets=True)
        steps, once = Counter(t for _, t, _ in world.calls), Counter(t for _, t, _ in whole.calls)
        questions += len(asked)
        if not asked:
            assert plan.state == "done"
            assert all(steps[t] == once[t] for t in steps if t != "read_project_file"), die_at
        elif answer:
            assert plan.state == "done" and sum(steps.values()) <= sum(once.values()) + len(asked), (die_at, plan.reply)
        else:
            assert all(steps[t] <= once[t] for t in steps if t != "read_project_file"), die_at
            assert plan.state != "done" and re.search("decided not to run it again|not running any more", plan.reply), die_at
    assert questions >= 6  # start_fix, tests, patch, tests again, finish_fix, start the app


def interrupted_step(tmp_path, completion=None, known_for=10_000.0, answer=None):
    """A plan whose step was sent, and what the device says about it afterwards (None: it has no record)."""
    world, plan = Devices(), Run("run the tests of app-a")
    store = PlanStore(tmp_path / "p.db")
    store.save(plan)
    real, sent = world.execute, []

    async def dies(*args, task_id, **kwargs):
        sent.append(task_id)
        raise Killed
    world.execute = dies
    with pytest.raises(Killed):
        asyncio.run(carry_out(world, store, plan))
    world.execute, world.known_for = real, known_for
    if completion:
        world.ledger[sent[0]] = dict(completion, task_id=sent[0])
    plan = again(store, plan.id)
    return world, plan, asyncio.run(carry_out(world, store, plan, answer))


def test_a_request_the_device_has_no_record_of(tmp_path):
    for name in ("never", "reset"):
        (tmp_path / name).mkdir()
    world, _, asked = interrupted_step(tmp_path / "never")  # it keeps records for longer, so it never arrived
    assert len(world.calls) == 1 and not asked
    world, _, asked = interrupted_step(tmp_path / "reset", known_for=0.0, answer=False)  # set up again meanwhile
    assert world.calls == [] and "may have run" in asked[0]


def test_an_approval_nobody_could_answer_is_asked_again_but_a_refusal_stands(tmp_path):
    for name, error, calls in (("late", NOT_ANSWERED, 1), ("no", "Declined, rejected by policy, or timed out.", 0)):
        (tmp_path / name).mkdir()
        world, plan, asked = interrupted_step(tmp_path / name, {"success": False, "result": {}, "error": error})
        assert len(world.calls) == calls and not asked
        assert "1 failed" in plan.reply if calls else "Declined" in plan.reply


def test_an_app_that_has_ended_meanwhile_is_not_reported_as_running(tmp_path):
    whole, _, writes = undisturbed(tmp_path)
    for answer in (True, False):
        world, plan = Devices(), Run(TEXT)
        store = DyingStore(tmp_path / f"app-{answer}.db")
        store.save(plan)
        store.die_at = writes - 2  # the app was started and noted; a step after it was under way
        with pytest.raises(Killed):
            asyncio.run(carry_out(world, store, plan))
        assert world.apps
        world.apps.clear()
        store.dead, store.die_at = False, None
        plan = again(store, plan.id)
        asked = asyncio.run(carry_out(world, store, plan, answer))
        assert len(asked) == 1 and "not running any more" in asked[0]
        assert ("is running (" in plan.reply) is answer and (plan.state == "done") is answer


def test_a_lost_connection_pauses_the_plan_and_its_result_is_fetched_afterwards(tmp_path):
    world, plan = Devices(), Run("run the tests of app-a")
    world.code = FIXED
    store = PlanStore(tmp_path / "p.db")
    store.save(plan)
    real, seen = world.execute, []

    async def link_breaks(*args, **kwargs):
        await real(*args, **kwargs)  # it ran there, but the answer does not arrive
        world.online_now = False
        raise Unreachable("no answer in time")

    async def scenario():
        world.execute = link_breaks
        working = asyncio.ensure_future(carry_out(world, store, plan))
        await until(lambda: plan.waiting_for)
        seen.append((plan.waiting_for, plan.state, plan.finished_at))
        world.execute, world.online_now = real, True
        await asyncio.wait_for(working, 10)
    asyncio.run(scenario())
    assert seen == [("gpu", "running", None)] and plan.waiting_for is None
    assert plan.state == "done" and len(world.calls) == 1


def test_notes_of_another_version_stop_the_plan(tmp_path):
    world, plan = Devices(), Run("run the tests of app-a")
    store = PlanStore(tmp_path / "p.db")
    store.save(plan)
    store.begin(plan.id, 1, "offers", "something else")
    plan = again(store, plan.id)
    asyncio.run(carry_out(world, store, plan))
    assert plan.state == "failed" and "do not fit" in plan.reply and world.calls == []


def test_finished_plans_keep_their_reply_but_not_the_code_they_worked_with(tmp_path):
    world, plan = Devices(), Run(TEXT)
    store = PlanStore(tmp_path / "p.db")
    store.save(plan)
    asyncio.run(carry_out(world, store, plan))
    assert FIXED.strip().encode()[-12:] in (tmp_path / "p.db").read_bytes() and len(store.steps(plan.id)) > 10
    store.finish(plan)
    assert store.steps(plan.id) == [] and store.runs(finished=False) == []
    assert store.runs(finished=True)[0][0].reply == plan.reply
    store.close()
    assert (tmp_path / "p.db").stat().st_mode & 0o777 == 0o600
    assert b"def add(a, b)" not in (tmp_path / "p.db").read_bytes()


@pytest.mark.parametrize("text, meaning", [("yes", True), ("Run it again", True), ("again!", True), ("aama", True),
                                           ("no", False), ("Stop here", False), ("vendam", False),
                                           ("yes, and delete the logs", None), ("run the tests", None), ("stop app-a", None)])
def test_answers(text, meaning):
    assert again_or_stop(text) is meaning


def test_the_ledger_knows_for_how_long_it_is_complete(tmp_path):
    ledger = TaskLedger(tmp_path / "t.db")
    assert 0 <= ledger.known_for() < 5
    with ledger._conn() as c:
        c.execute("UPDATE complete_since SET at = at - 1000")
    assert 995 < TaskLedger(tmp_path / "t.db").known_for() < 1010
    now = time.time()
    with ledger._conn() as c:
        c.executemany("INSERT INTO tasks VALUES (?, 'completed', NULL, ?)",
                      [(f"t{i}", now - i / 10) for i in range(KEEP_ROWS + 5)])
    pruned = TaskLedger(tmp_path / "t.db")
    assert pruned.get("t0")[0] == "completed" and pruned.get(f"t{KEEP_ROWS + 1}")[0] is None
    assert pruned.known_for() < KEEP_ROWS / 10 + 5  # older tasks may be missing now


# --- real processes ---------------------------------------------------------------------------------------------------

class Process:
    """A JARVIS node as its own process, used through its control API."""

    def __init__(self, root, name):
        self.data, self.name, self.port, self.proc = root / name, name, free_port(), None
        self.mesh_port = free_port()

    async def start(self):
        env = {**os.environ, "OLLAMA_BASE_URL": "http://127.0.0.1:9", "JARVIS_OWNER_PIN_HASH": "",
               "XDG_CACHE_HOME": str(self.data.parent / "cache")}
        with (self.data.parent / f"{self.name}.log").open("a") as log:
            self.proc = subprocess.Popen([sys.executable, "-m", "agent.jarvis_agent.node", "run", "--data-dir", str(self.data),
                                          "--name", self.name, "--host", "127.0.0.1", "--port", str(self.mesh_port),
                                          "--control-port", str(self.port), "--no-discovery"], cwd=ROOT, env=env,
                                         stdout=log, stderr=log)

        async def up():
            try:
                return (await self.get("/status"))["device_id"]
            except (httpx.TransportError, OSError):
                assert self.proc.poll() is None, (self.data.parent / f"{self.name}.log").read_text()[-3000:]
        self.device_id = await until(up, timeout=40)

    def kill(self):
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()

    async def call(self, method, path, **kwargs):
        token = (self.data / "control.token").read_text()
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=20) as client:
            reply = await client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
        assert reply.status_code == 200, reply.text
        return reply.json()

    def get(self, path):
        return self.call("GET", path)

    def post(self, url, **body):
        return self.call("POST", url, json=body)

    async def run_of(self, run_id):
        return await self.get(f"/runs/{run_id}")

    async def approve(self, tool=None, timeout=20):
        async def next_one():
            return next((a for a in await self.get("/approvals") if tool in (None, a["tool_name"])), None)
        asked = await until(next_one, timeout=timeout)
        await self.post(f"/approvals/{asked['approval_id']}", approved=True)
        return asked


def started(gate_entries):
    return Counter(e["tool"] for e in gate_entries if e["event"] == "run")


@pytest.mark.parametrize("kill_at", ["tests_wait_for_approval", "patch_waits_for_approval", "patch_approved"])
def test_killing_the_phone_in_the_middle_of_a_fix(tmp_path, kill_at):
    async def scenario():
        folder, phone = project(tmp_path), Process(tmp_path, "phone")
        gpu = node(tmp_path, "gpu-pc", ["qwen3:4b"], [code(FIXED)])  # only one answer: a second one would fail
        await gpu.start()
        try:
            gpu.add_project(str(folder))
            await phone.start()
            offer = gpu.create_pair_offer(OWNER)
            await phone.post("/pair/join", address=f"127.0.0.1:{gpu.mesh.port}", code=offer["code"])
            await phone.post(f"/peers/{gpu.identity.device_id}/scopes", scopes=OWNER)

            async def ready():
                peer = (await phone.get("/peers"))[0]
                return peer["connected"] and peer["capabilities"].get("projects")
            await until(ready)
            work = await phone.post("/assist", text="fix the failing tests in app-a")

            async def waiting(tool):
                await until(lambda: [r for r in gpu.executor._requests.values() if r.tool_name == tool], timeout=20)
            await waiting("run_project_command")
            if kill_at != "tests_wait_for_approval":
                await phone.approve("run_project_command")
                await waiting("write_project_file")
            if kill_at == "patch_approved":
                await phone.approve("write_project_file")
                await until(lambda: started(gpu.gate.audit.entries(200))["write_project_file"])
            phone.kill()
            await until(lambda: not gpu.mesh.is_connected(phone.device_id))

            await phone.start()
            resumed = await phone.run_of(work["id"])
            assert resumed["resumed"] == 1 and resumed["text"] == work["text"]

            async def finished():
                for asked in await phone.get("/approvals"):
                    await phone.post(f"/approvals/{asked['approval_id']}", approved=True)
                found = await phone.run_of(work["id"])
                assert found["state"] != "needs_input", found["reply"]
                return found if found["finished_at"] else None
            done = await until(finished, timeout=40)
            assert done["state"] == "done", done["reply"]
            assert git(folder, "show", f"{done['branch']}:calc.py") == FIXED and (folder / "calc.py").read_text() == BROKEN

            audit = gpu.gate.audit.entries(500)
            assert started(audit) == {"start_fix": 1, "run_project_command": 2, "read_project_file": 1,
                                      "write_project_file": 1, "finish_fix": 1}  # nothing ran twice
            assert len(gpu.backend.calls) == 1
            kept = await phone.get(f"/runs/{work['id']}/approvals")
            assert [a["tool"] for a in kept] == ["run_project_command", "write_project_file", "run_project_command"]
            assert all(a["decision"] == "approved" for a in kept)
            assert "plan_resumed" in {e["event"] for e in (await phone.get("/audit?limit=200"))["entries"]}
        finally:
            if phone.proc:
                phone.kill()
            await gpu.stop()
    run(scenario(), timeout=110)


def slow_project(root):
    """Tests that write a line each time they start, then take a while."""
    folder = project(root)
    (folder / "calc.py").write_text(FIXED)
    (folder / "test_calc.py").write_text(
        "import time\nfrom pathlib import Path\n\n\ndef test_slow():\n"
        f"    with Path({str(folder / 'started')!r}).open('a') as fh:\n        fh.write('x')\n"
        f"    while not Path({str(folder / 'go')!r}).exists():\n        time.sleep(0.05)\n")
    return folder


def times_started(root):
    signal = root / "code" / "app-a" / "started"  # in the project: the command can't write anywhere else
    return len(signal.read_text()) if signal.exists() else 0


@pytest.mark.parametrize("both, again", [(False, None), (True, True), (True, False)])
def test_killing_the_devices_while_a_step_runs(tmp_path, both, again):
    """Only the phone dies: the running step is picked up again. Both die: nobody knows, so the owner is asked."""
    async def scenario():
        folder, phone, gpu = slow_project(tmp_path), Process(tmp_path, "phone"), Process(tmp_path, "gpu-pc")
        try:
            await asyncio.gather(phone.start(), gpu.start())
            await gpu.post("/projects", path=str(folder))
            offer = await gpu.post("/pair/offer", scopes=OWNER)
            await phone.post("/pair/join", address=f"127.0.0.1:{gpu.mesh_port}", code=offer["code"])
            await phone.post(f"/peers/{gpu.device_id}/scopes", scopes=OWNER)

            async def ready():
                return (await phone.get("/peers"))[0]["capabilities"].get("projects")
            await until(ready)
            work = await phone.post("/assist", text="run the tests of app-a")
            await phone.approve("run_project_command")
            await until(lambda: times_started(tmp_path) == 1, timeout=20)
            phone.kill()
            if both:
                gpu.kill()
                await gpu.start()
            await phone.start()

            if both:
                async def asks():
                    found = await phone.run_of(work["id"])
                    return found if found["state"] == "needs_input" else None
                question = await until(asks, timeout=40)
                assert "may have run" in question["reply"] and question["choices"] == [AGAIN, STOP]
                assert times_started(tmp_path) == 1
                answered = await phone.post("/assist", text="yes" if again else "no")
                assert answered["id"] == work["id"]  # an answer, not a new request
                if again:
                    await phone.approve("run_project_command")  # the old approval is not used again
                    await until(lambda: times_started(tmp_path) == 2, timeout=20)
            (tmp_path / "code" / "app-a" / "go").write_text("")

            async def finished():
                found = await phone.run_of(work["id"])
                return found if found["finished_at"] else None
            done = await until(finished, timeout=40)
            if again is False:
                assert done["state"] == "failed" and "you decided not to run it again" in done["reply"]
            else:
                assert done["state"] == "done" and "1 passed, exit code 0" in done["reply"], done["reply"]
            assert times_started(tmp_path) == (2 if again else 1)
        finally:
            (tmp_path / "code" / "app-a" / "go").write_text("")  # ends what a killed node left running
            for n in (phone, gpu):
                if n.proc:
                    n.kill()
    run(scenario(), timeout=110)


def test_stopping_the_node_keeps_the_plan_and_a_project_on_this_device_is_continued(tmp_path, monkeypatch):
    """An ordinary restart, and the project is on the restarted device itself: its fix branch must survive."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    async def scenario():
        folder = project(tmp_path)
        laptop = node(tmp_path, "laptop", ["qwen3:4b"], [code(FIXED)])
        await laptop.start()
        laptop.add_project(str(folder))
        work = laptop.assistant.start("fix the failing tests in app-a")

        async def approve(on, tool):
            asked = await until(lambda: [a for a in on.pending_approvals() if a["tool_name"] == tool])
            on.decide(asked[0]["approval_id"], True)
        await approve(laptop, "run_project_command")
        await until(lambda: [a for a in laptop.pending_approvals() if a["tool_name"] == "write_project_file"])
        branch = work.branch
        await laptop.stop()
        assert git(folder, "branch", "--list", branch).strip()

        back = node(tmp_path, "laptop", ["qwen3:4b"], [])
        await back.start()
        try:
            await approve(back, "write_project_file")  # nothing had run, so it just asks again
            await approve(back, "run_project_command")
            await until(lambda: back.assistant.runs[work.id].finished_at)
            done = back.assistant.runs[work.id]
            assert done.state == "done" and done.branch == branch, done.reply
            assert git(folder, "show", f"{branch}:calc.py") == FIXED and (folder / "calc.py").read_text() == BROKEN
        finally:
            await back.stop()
        later = node(tmp_path, "laptop", [], [])  # finished plans are still there, and do not start again
        assert later.assistant.runs[work.id].reply == done.reply and later.assistant.store.runs(finished=False) == []
    run(scenario(), timeout=60)


@pytest.mark.parametrize("why", ["emergency stop", "too old"])
def test_plans_that_must_not_continue_are_ended_and_say_so(tmp_path, why):
    async def scenario():
        laptop = node(tmp_path, "laptop", [])
        store = laptop.assistant.store
        store.save(Run("run the tests of app-a", id="run-x", state="running",
                       steps=[{"name": "locate_project", "status": "done", "detail": "", "at": 1.0}]))
        if why == "too old":
            store._run("UPDATE plans SET updated_at = updated_at - 90000")
        else:
            (laptop.data_dir / "estop.json").write_text(json.dumps({"active": True, "id": "e", "ts": 1.0, "by": "x"}))
            laptop.mesh._load_estop()
        await laptop.start()
        try:
            ended = laptop.assistant.runs["run-x"]
            assert ended.state == "failed" and "did not continue" in ended.reply and "locate_project" in ended.reply
            assert store.runs(finished=False) == []
        finally:
            await laptop.stop()
    run(scenario())


def test_a_peer_learns_only_about_its_own_tasks(tmp_path):
    async def scenario():
        phone, gpu, other = (node(tmp_path, n, []) for n in ("phone", "gpu-pc", "other"))
        for n in (phone, gpu, other):
            await n.start()
        try:
            await pair(phone, gpu)
            await pair(other, gpu, scopes=["status", "delegate"])
            asking = asyncio.ensure_future(phone.mesh.delegate(gpu.identity.device_id, "run_shell_command",
                                                              {"command": "echo hello"}, task_id="t-1"))
            asked = (await until(phone.pending_approvals))[0]
            assert (await phone.mesh.task_state(gpu.identity.device_id, "t-1"))["state"] == "running"
            phone.decide(asked["approval_id"], True)
            await asking
            mine = await phone.mesh.task_state(gpu.identity.device_id, "t-1")
            assert mine["state"] == "completed" and "hello" in mine["completion"]["result"]["stdout"]
            theirs = await other.mesh.task_state(gpu.identity.device_id, "t-1")
            assert theirs["state"] == "unknown" and theirs["completion"] is None
            gpu.set_scopes(other.identity.device_id, ["status"])
            with pytest.raises(MeshError, match="scope"):
                await other.mesh.task_state(gpu.identity.device_id, "t-1")
        finally:
            for n in (phone, gpu, other):
                await n.stop()
    run(scenario())
