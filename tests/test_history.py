"""The task history: opt-in, in the owner's timezone, and it asks when several projects match."""

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from agent.jarvis_agent.node import build_control_app
from planning.history import PLACE, find_reference, period
from planning.intents import IntentRouter
from planning.runner import PlanRunner, Run
from tests.test_assistant import FIXED, ask, code, environment, node, pair, project  # noqa: F401
from tests.test_mesh import run
from tests.test_planning import FakeWorld, offer

INDIA = ZoneInfo("Asia/Kolkata")


@pytest.mark.parametrize("text, when, rest, alone", [
    ("continue yesterday's project", "yesterday", "", True),
    ("Please continue with the project I worked on yesterday.", "yesterday", "", True),
    ("carry on with the work from last night", "last night", "", True),
    ("continue where I left off", None, "", True),
    ("resume my last project", None, "", True),
    ("nethu project continue pannu", "nethu", "", True),
    ("munthanethu project continue pannunga", "munthanethu", "", True),
    ("நேற்று project continue pannu", "நேற்று", "", True),
    ("Continue yesterday's project, fix the pending errors and run the tests", "yesterday",
     "fix the pending errors and run the tests", False),
    ("run the tests of yesterday's project", "yesterday", f"run the tests of {PLACE}", False),
    ("fix the project I was working on last Monday", "last Monday", f"fix {PLACE}", False)])
def test_references_to_earlier_work(text, when, rest, alone):
    found = find_reference(text)
    assert (found.when, found.rest, found.only_continue) == (when, rest, alone)


@pytest.mark.parametrize("text", ["continue", "run the tests of app-a", "yesterday it rained", "fix my project",
                                  "remember that yesterday's project was hard"])
def test_no_reference(text):
    assert find_reference(text) is None


def test_days_are_the_owners_days():
    now = datetime(2026, 12, 19, 1, 30, tzinfo=INDIA)  # Saturday; in UTC it is still Friday
    assert [d.isoformat() for d in period("yesterday", now)] == ["2026-12-18T00:00:00+05:30", "2026-12-19T00:00:00+05:30"]
    assert period("nethu", now) == period("Yesterday", now) == period("1 day ago", now) == period("friday", now)
    assert period("day before yesterday", now) == period("munthanethu", now) == period("2 days ago", now)
    assert [d.day for d in period("last saturday", now)] == [12, 13]  # not today
    assert [d.day for d in period("last week", now)] == [7, 14]
    assert [(d.day, d.hour) for d in period("last night", now)] == [(18, 18), (19, 4)]
    assert period(None, now)[0] < period("last week", now)[0]


def test_a_day_with_a_clock_change_has_its_real_length():
    berlin = datetime(2026, 3, 30, 12, tzinfo=ZoneInfo("Europe/Berlin"))
    start, end = period("yesterday", berlin)
    assert end.timestamp() - start.timestamp() == 23 * 3600


# --- in a plan ---------------------------------------------------------------------------------------

class World(FakeWorld):
    def __init__(self, past, **kw):
        super().__init__([FIXED], **kw)
        self.before = past

    async def offers(self):
        found = await super().offers()
        return [*found, offer("laptop", ["app-a", "shop"], tools=found[1].capabilities["tools"])]

    async def past(self, when, now):
        return self.before


def task(name="app-a", state="failed", kind="fix_errors", device="gpu"):
    return {"project": name, "device_id": device, "device": device, "task_type": kind, "state": state, "told": "told"}


def carry_out(world, text, chosen=None):
    return asyncio.run(PlanRunner(world, IntentRouter()).handle(text, Run(text, chosen=chosen)))


def past(*tasks, on=True):
    from planning.history import Past
    return Past(on, list(tasks))


def test_it_goes_on_with_what_did_not_work_on_the_same_device():
    world = World(past(task()))
    done = carry_out(world, "continue yesterday's project")
    assert done.state == "done" and done.intent["task_type"] == "fix_errors" and done.intent["project"] == "app-a"
    assert {c[0] for c in world.calls} == {"gpu"} and "you worked on it there" in done.schedule["reason"]


def test_the_example_of_the_target_document():
    done = carry_out(World(past(task())), "Continue yesterday's project, fix the pending errors, run the tests and "
                                          "prepare a report.")
    assert [(p["task_type"], p["project"]) for p in done.parts] == [("fix_errors", "app-a"), ("run_tests", "app-a")]
    assert done.state == "done"


def test_several_projects_are_a_question_and_the_answer_is_used():
    world = World(past(task(), task("shop", device="laptop")))
    asked = carry_out(world, "continue yesterday's project")
    assert asked.state == "needs_input" and asked.choices == ["app-a", "shop"] and world.calls == []
    done = carry_out(world, "continue yesterday's project", chosen="app-a")
    assert done.state == "done" and done.intent["project"] == "app-a"


@pytest.mark.parametrize("world, reply", [
    (World(past(on=False)), "history is off"), (World(past()), "no record"),
    (World(past(task(state="done"))), "What shall I do"), (World(past(task("gone"))), "no known device has it")])
def test_it_says_why_it_cannot_go_on(world, reply):
    done = carry_out(world, "continue yesterday's project")
    assert done.state in ("needs_input", "failed") and reply in done.reply and world.calls == []


def test_a_story_about_yesterday_starts_nothing():
    world = World(past(task()))
    world.answers = ["Sorry to hear that."]
    done = carry_out(world, "the project I worked on yesterday was boring")
    assert done.parts[0]["task_type"] == "chat" and world.calls == []


# --- on real nodes -----------------------------------------------------------------------------------

def test_finished_tasks_are_kept_only_after_opting_in(tmp_path):
    from fastapi.testclient import TestClient

    project(tmp_path)

    async def scenario():
        phone, gpu = node(tmp_path, "phone", ["qwen3:0.6b"]), node(tmp_path, "gpu-pc", ["qwen3:4b"], [code(FIXED)])
        await phone.start()
        await gpu.start()
        try:
            gpu.add_project(str(tmp_path / "code" / "app-a"))
            await pair(phone, gpu)
            await ask(phone, "run the tests of app-a")
            assert phone.assistant.history() == []  # off by default
            phone.change_settings(task_history=True, timezone="Asia/Kolkata")
            failed, _ = await ask(phone, "run the tests of app-a")
            await phone.assistant.wait(failed.id, 10)
            (kept,) = phone.assistant.history()
            assert (kept["project"], kept["device"], kept["task_type"], kept["state"]) == (
                "app-a", "gpu-pc", "run_tests", "failed")
            assert phone.runtime.memory.get(kept["id"]).share_scope == "local_only"
            assert gpu.assistant.history() == []
            assert phone.assistant.feedback(failed.id, False, "the summary was too long")
            assert phone.assistant.history()[0]["feedback"] == {"good": False, "note": "the summary was too long"}
            fixed, _ = await ask(phone, "fix the errors of today's project")
            assert fixed.state == "done" and "app-a" in fixed.reply, fixed.reply
            await phone.assistant.wait(fixed.id, 10)
            assert [t["task_type"] for t in phone.assistant.history()] == ["fix_errors", "run_tests"]
        finally:
            await phone.stop()
            await gpu.stop()
        return phone
    phone = run(scenario(), timeout=60)

    api = TestClient(build_control_app(phone), headers={"Authorization": f"Bearer {phone.control_token}"},
                     base_url="http://127.0.0.1")
    assert api.get("/settings").json() == {"task_history": True, "timezone": "Asia/Kolkata"}
    assert api.put("/settings", json={"timezone": "Mars/Base"}).status_code == 400
    assert api.put("/settings", json={"task_history": False}).json() == {"task_history": False, "timezone": "Asia/Kolkata"}
    assert len(api.get("/history").json()) == 2
    assert api.post("/runs/run-unknown/feedback", json={"good": True}).status_code == 404
