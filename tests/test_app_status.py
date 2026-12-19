""" "Is my timetable scheduler backend running at home?": the intent, the look at real processes, and the answer."""

import asyncio
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent.jarvis_agent.coding.app_status import app_status
from planning import IntentRouter, TaskType, Vocabulary
from planning.requests import understand
from planning.runner import PlanRunner, _duration
from security.policy import Origin, default_engine
from shared.constants import RiskLevel
from tests.test_assistant import ask, environment, node, pair, project  # noqa: F401
from tests.test_hub_approvals import until
from tests.test_hub_hardening import free_port
from tests.test_mesh import run
from tests.test_planning import FakeWorld, offer

T = TaskType
V = Vocabulary(["app-a", "AI_CLUB_WEBSITE", "timetable-scheduler"], {"me": "phone", "lap": "laptop"}, "me")
SERVER = ("import http.server, sys\n"
          "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), http.server.BaseHTTPRequestHandler).serve_forever()\n")


# --- understanding the question ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, project_name, device", [
    ("is my timetable scheduler backend running at home?", "timetable-scheduler", None),
    ("Jarvis, check whether my timetable scheduler backend is running at home.", "timetable-scheduler", None),
    ("is app-a running on the laptop", "app-a", "lap"),
    ("is the AI club website still up?", "AI_CLUB_WEBSITE", None),
    ("is app-a down", "app-a", None),
    ("app-a running?", "app-a", None),
    ("app-a ஓடுதா", "app-a", None),
])
def test_questions_about_a_running_app(text, project_name, device):
    (part,) = understand(IntentRouter(), text, V).parts
    assert (part.intent.task_type, part.intent.project, part.intent.device) == (T.APP_STATUS, project_name, device)


@pytest.mark.parametrize("text, task_type", [
    ("why is app-a running slow?", T.CHAT), ("is it safe to run app-a?", T.CHAT), ("start app-a", T.RUN_APP),
    ("is the laptop running?", T.STATUS_CHECK), ("which devices are online?", T.STATUS_CHECK), ("run app-a", T.RUN_APP)])
def test_other_questions_stay_what_they_were(text, task_type):
    assert understand(IntentRouter(), text, V).parts[0].intent.task_type == task_type


def test_something_unknown_is_not_taken_for_the_only_project():
    request = understand(IntentRouter(), "is firefox running?", Vocabulary(["app-a"], {"me": "phone"}, "me"))
    assert "firefox" in request.question and request.parts[0].intent.project is None


def test_start_and_check_is_two_steps_and_a_condition_is_not_ignored():
    both = understand(IntentRouter(), "run app-a and check if it's running", V)
    assert [(p.intent.task_type, p.intent.project) for p in both.parts] == [(T.RUN_APP, "app-a"), (T.APP_STATUS, "app-a")]
    request = understand(IntentRouter(), "is app-a running? if not, start it", V)
    assert request.parts == [] and "conditions" in request.question  # starting it anyway could start it twice


# --- looking at real processes ----------------------------------------------------------------------------------------

@pytest.fixture
def programs():
    started = []

    def start(folder, *command):
        started.append(subprocess.Popen(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        return started[-1]
    yield start
    for p in started:
        p.kill()
        p.wait()


def look_until(check, *roots, **kwargs):
    deadline = time.monotonic() + 15
    while True:
        found = app_status([Path(r) for r in roots], **kwargs)
        if check(found):
            return found
        assert time.monotonic() < deadline, found
        time.sleep(0.05)


def test_a_server_in_the_project_is_found_with_port_and_uptime(tmp_path, programs):
    shop, port = tmp_path / "shop", free_port()
    (shop / "backend").mkdir(parents=True)
    (shop / "backend" / "serve.py").write_text(SERVER)
    assert app_status([shop]) == {"success": True, "running": False, "apps": [], "other_programs": 0}
    server = programs(shop / "backend", sys.executable, "serve.py", str(port), "--token=ghp_" + "a1B2" * 9)
    (app,) = look_until(lambda f: f["running"], shop)["apps"]
    assert (app["pid"], app["ports"], app["folder"], app["part"]) == (server.pid, [port], "backend", "backend")
    assert 0 <= app["uptime_seconds"] < 30 and not app["started_by_jarvis"]
    assert "serve.py" in app["command"] and "a1B2a1B2" not in app["command"]
    assert app_status([tmp_path / "shop-old"])["running"] is False  # a similar folder name is another project
    assert app_status([shop], others=[shop / "backend"])["running"] is False  # a project of its own inside it
    server.kill()
    server.wait()
    assert app_status([shop])["running"] is False


def test_the_start_command_counts_without_a_port_and_other_programs_do_not(tmp_path, programs):
    (tmp_path / "main.py").write_text("import time\ntime.sleep(60)\n")
    (tmp_path / "notes.py").write_text("import time\ntime.sleep(60)\n")
    programs(tmp_path, sys.executable, "notes.py")
    programs(tmp_path, shutil.which("bash") or "sh", "-c", "read x < /dev/null; sleep 60; true")
    found = look_until(lambda f: f["other_programs"], tmp_path)
    assert not found["running"]
    main = programs(tmp_path, sys.executable, "main.py")
    (app,) = look_until(lambda f: f["running"], tmp_path)["apps"]
    assert app["pid"] == main.pid and app["ports"] == []


def test_a_launcher_and_its_server_are_one_application(tmp_path, programs):
    port = free_port()
    (tmp_path / "serve.py").write_text(SERVER)
    (tmp_path / "main.py").write_text("import subprocess, sys\nsubprocess.run([sys.executable, 'serve.py', sys.argv[1]])\n")
    main = programs(tmp_path, sys.executable, "main.py", str(port))
    try:
        (app,) = look_until(lambda f: f["apps"] and f["apps"][0]["ports"], tmp_path)["apps"]
        assert app["pid"] == main.pid and app["ports"] == [port] and "main.py" in app["command"]
    finally:
        subprocess.run(["pkill", "-P", str(main.pid)], check=False)


# --- the policy and the whole way ---------------------------------------------------------------------------------------

def test_it_is_safe_for_the_owner_and_changes_nothing(tmp_path):
    engine = default_engine()
    assert engine.evaluate("app_status", {"project_path": str(tmp_path)}).risk == RiskLevel.SAFE
    assert engine.evaluate("app_status", {"project_path": str(tmp_path)}, Origin.UNTRUSTED).risk == RiskLevel.CONFIRM


def test_asked_on_the_phone_answered_by_the_device_with_the_project(tmp_path):
    async def scenario():
        folder, port = project(tmp_path, "timetable-scheduler"), free_port()
        (folder / "main.py").write_text(SERVER.replace("int(sys.argv[1])", str(port)))
        phone, home, other = node(tmp_path, "phone", []), node(tmp_path, "home-pc", []), node(tmp_path, "laptop", [])
        for n in (phone, home, other):
            await n.start()
        home.add_project(str(folder))
        await pair(phone, home)
        await pair(phone, other)
        question = "is my timetable scheduler backend running at home?"
        try:
            before, asked = await ask(phone, question)
            assert before.state == "done" and not asked and "is not running on home-pc" in before.reply, before.reply

            begun, _ = await ask(phone, "start timetable-scheduler")
            assert begun.state == "done", begun.reply
            after, asked = await ask(phone, question)
            assert not asked and after.reply.startswith("Yes, timetable-scheduler is running on home-pc"), after.reply
            assert f"port {port}" in after.reply and "main.py" in after.reply
            used = [e["tool"] for e in home.gate.audit.entries(100) if e["event"] == "run"]
            assert used.count("app_status") == 2
            assert not [e for e in other.gate.audit.entries(100) if e["event"] == "run"]

            await home.stop()
            await until(lambda: not phone.mesh.is_connected(home.identity.device_id))
            gone, _ = await ask(phone, question)
            assert gone.state == "failed" and "home-pc is offline, so I can't tell" in gone.reply
            assert phone.mesh.queue.entries() == []  # not kept for later
        finally:
            for n in (phone, home, other):
                await n.stop()
    run(scenario(), timeout=60)


class Holders(FakeWorld):
    """app-a on two devices; `found` is what each of them sees."""

    def __init__(self, found, tools=("app_status",), online=True):
        super().__init__()
        self.found, self.tools, self.online = found, list(tools), online

    async def offers(self):
        return [offer("me", tools=self.tools), offer("gpu", ["app-a"], tools=self.tools, online=self.online),
                offer("lap", ["app-a"], tools=self.tools)]

    async def execute(self, device_id, tool, arguments, **kwargs):
        assert tool == "app_status" and arguments == {}
        return {"success": True, "result": {"success": True, "other_programs": 0, "apps": self.found[device_id]}}


def answer(world, text):
    return asyncio.run(PlanRunner(world, IntentRouter()).handle(text))


def test_every_device_with_the_project_is_checked_and_the_backend_is_not_the_frontend():
    vite = {"pid": 5, "command": "npm run dev", "ports": [5173], "folder": "frontend", "uptime_seconds": 7300,
            "part": "frontend"}
    world = Holders({"gpu": [vite], "lap": []})
    both = answer(world, "is app-a running?")
    assert "Yes, app-a is running on gpu: `npm run dev` in frontend/, for 2 hours, port 5173." in both.reply
    assert "No, app-a is not running on lap." in both.reply
    backend = answer(world, "is the app-a backend running?")
    assert "No, the backend of app-a is not running on gpu. Something else of it is: `npm run dev`" in backend.reply
    only = answer(world, "is app-a running on lap?")
    assert "gpu" not in only.reply


def test_what_could_not_be_checked_is_said():
    away = answer(Holders({"lap": []}, online=False), "is app-a running?")
    assert "gpu is offline, so I can't tell" in away.reply and "not running on lap" in away.reply
    old = answer(Holders({}, tools=("run_project_command",)), "is app-a running?")
    assert old.state == "failed" and "needs an update" in old.reply


def test_durations():
    assert [_duration(s) for s in (5, 60, 3600, 7300, 90000, 200000)] == [
        "for less than a minute", "for 1 minute", "for 1 hour", "for 2 hours", "for 1 day", "for 2 days"]
