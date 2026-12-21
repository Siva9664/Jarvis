""" "My AI club website is on my Ubuntu system" is kept as a link between project, device and service, and is used."""

import asyncio

import pytest

from planning.intents import IntentRouter, TaskType, Vocabulary
from planning.runner import PlanRunner
from tests.test_assistant import ask, environment, node, pair, project  # noqa: F401
from tests.test_mesh import run
from tests.test_planning import FakeWorld, offer

PROJECT = "AI_CLUB_WEBSITE"
KNOWN = Vocabulary(projects=["app-a", PROJECT, "timetable-scheduler"],
                   devices={"p": "phone", "u": "priya-box", "g": "GPU-PC"}, this_device="p",
                   systems={"p": "Android", "u": "Ubuntu 24.04", "g": "Windows 11"})


def understood(text, **more):
    return IntentRouter().recognize(text, Vocabulary(**{**KNOWN.__dict__, **more}))


@pytest.mark.parametrize("text, name, device, service", [
    ("my AI Club website is on my Ubuntu system", PROJECT, "u", "website"),
    ("Remember that my AI Club website is hosted on my Ubuntu system.", PROJECT, "u", "website"),
    ("remember my ai club server is running on the Ubuntu machine", PROJECT, "u", "server"),
    ("The timetable scheduler runs on the GPU-PC", "timetable-scheduler", "g", ""),
    ("app-a is on this device", "app-a", "p", "")])
def test_statements_become_links(text, name, device, service):
    found = understood(text)
    assert (found.task_type, found.project, found.device, found.content) == (TaskType.LINK_PROJECT, name, device, service)


def test_two_devices_with_that_system_are_asked_about_instead_of_saving_a_note():
    both = {"p": "Ubuntu 22.04", "u": "Ubuntu 24.04", "g": "Windows 11"}
    text = "Remember that my AI Club website is on my Ubuntu system."
    found = understood(text, systems=both)
    assert found.task_type == TaskType.LINK_PROJECT and found.device is None
    assert "phone and priya-box both fit" in found.question
    assert understood(f"{PROJECT} is on priya-box", systems=both).device == "u"  # the answer it asks for
    assert understood("remember my printer is on my Ubuntu system", systems=both).task_type == TaskType.MEMORY_STORE


@pytest.mark.parametrize("text, kind", [
    ("is my AI club website on my Ubuntu system?", None), ("what is on my Ubuntu system", None),
    ("my AI club website is not on my Ubuntu system", None), ("my exam is on Monday", TaskType.CHAT),
    ("my keys are on the phone table", TaskType.CHAT), ("AI club website is running on my Ubuntu system", TaskType.APP_STATUS),
    ("remember my exam is on Monday", TaskType.MEMORY_STORE)])
def test_other_sentences_do_not(text, kind):
    found = understood(text).task_type
    assert found != TaskType.LINK_PROJECT and kind in (None, found)


def test_checking_a_server_means_whether_it_runs_once_it_is_known_where():
    links = {PROJECT: {"website": "u"}}
    for text in ("check my AI Club server", "Jarvis, check my AI club website", "ai club server check pannu"):
        assert understood(text, links=links).task_type == TaskType.APP_STATUS
        assert understood(text).task_type != TaskType.APP_STATUS  # as before without a link
    assert understood("check my AI club website for errors", links=links).task_type == TaskType.RUN_TESTS
    assert understood("check the tests of my AI club website", links=links).task_type == TaskType.RUN_TESTS


# --- in a plan -----------------------------------------------------------------------------------------

class World(FakeWorld):
    def __init__(self, links=None, laptop_online=True):
        super().__init__()
        self.known_links, self.laptop_online = links or {}, laptop_online

    async def offers(self):
        first, gpu = await super().offers()
        tools = [*gpu.capabilities["tools"], "app_status"]
        return [first, offer("gpu", ["app-a"], tools=tools),
                offer("laptop", ["app-a"], tools=tools, online=self.laptop_online)]


def carry_out(world, text):
    return asyncio.run(PlanRunner(world, IntentRouter()).handle(text))


def test_the_scheduler_uses_the_linked_device_and_no_other():
    world = World({"app-a": {"": "laptop"}})
    done = carry_out(world, "run the tests of app-a")
    assert {c[0] for c in world.calls} == {"laptop"} and "you told me app-a is there" in done.schedule["reason"]
    assert carry_out(World({"app-a": {"": "laptop"}}, laptop_online=False), "run the tests of app-a").state == "queued"
    named = World({"app-a": {"": "laptop"}})
    carry_out(named, "run the tests of app-a on gpu")  # what the message says counts more
    assert {c[0] for c in named.calls} == {"gpu"}
    gone = World({"app-a": {"": "sold-laptop"}})
    carry_out(gone, "run the tests of app-a")
    assert {c[0] for c in gone.calls} <= {"gpu", "laptop"} and gone.calls


def test_nothing_is_saved_while_it_is_unclear_which_device_is_meant():
    class TwoUbuntus(World):
        async def offers(self):
            found = await super().offers()
            for o in found[1:]:
                o.capabilities["os_name"] = "Ubuntu 24.04"
            return found

    world = TwoUbuntus()
    done = carry_out(world, "remember that app-a is on my Ubuntu system")
    assert done.state == "needs_input" and "gpu and laptop both fit" in done.reply, done.reply
    assert world.known_links == {}


def test_a_link_to_a_device_without_the_project_says_what_is_missing():
    world = World()
    done = carry_out(world, "app-a is on this device")
    assert done.state == "done" and "has not shared a project called app-a" in done.reply
    assert world.known_links == {"app-a": {"": "me"}}
    assert "does not have a project called app-a" in carry_out(world, "run the tests of app-a").reply


def test_told_on_the_phone_then_checked_on_the_linked_device(tmp_path):
    """The sentence of the target document, on real nodes. Only one device has the link, and only that one is asked."""
    project(tmp_path, PROJECT)

    async def scenario():
        phone, box = node(tmp_path, "phone", ["qwen3:0.6b"]), node(tmp_path, "priya-box", ["qwen3:0.6b"])
        own, mine = box.capabilities(), phone.capabilities()
        # Not the system of the computer running this test, which may be Ubuntu as well.
        phone.capabilities = phone.mesh.capabilities = lambda: {**mine, "os_name": "Android 16"}
        box.mesh.capabilities = lambda: {**own, "projects": [PROJECT], "os_name": "Ubuntu 24.04"}
        await phone.start()
        await box.start()
        try:
            box.add_project(str(tmp_path / "code" / PROJECT))
            await pair(phone, box)
            told, _ = await ask(phone, "Remember that my AI Club website is hosted on my Ubuntu system.")
            assert told.state == "done" and f"{PROJECT} is on priya-box" in told.reply, told.reply
            again, _ = await ask(phone, "my AI club website is on my Ubuntu system")
            assert again.state == "done"
            assert await phone.assistant.links() == {PROJECT: {"website": box.identity.device_id}}
            (kept,) = [r for r in phone.runtime.memory.list("project") if r.source == "project_link"]
            assert kept.share_scope == "local_only"
            checked, _ = await ask(phone, "Jarvis, check my AI Club server.")
            assert checked.parts[0]["task_type"] == "app_status" and "not running on priya-box" in checked.reply
            phone.runtime.memory.delete(kept.id)  # forgetting it on the memory page removes the link
            assert await phone.assistant.links() == {}
        finally:
            await phone.stop()
            await box.stop()
    run(scenario(), timeout=60)
