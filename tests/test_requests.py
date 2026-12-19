"""Several requests in one message: every one is carried out or named in the reply, never dropped."""

import asyncio
import itertools
import re
from pathlib import Path

import pytest

from planning import IntentRouter, PlanRunner, TaskType, Vocabulary, understand
from planning.requests import MAX_PARTS
from tests.test_assistant import FIXED, code, git, node, pair, project, snapshot
from tests.test_assistant import ask as ask_node
from tests.test_mesh import run as run_async
from tests.test_mesh_resilience import until
from tests.test_planning import FakeWorld, offer

T = TaskType
V = Vocabulary(["app-a", "shop", "rock and roll"], {"me": "phone", "gpu": "GPU-PC (Linux)", "lap": "laptop"}, "me")
ONE = Vocabulary(["app-a"], V.devices, "me")


def parts(text, vocabulary=V):
    got = understand(IntentRouter(), text, vocabulary)
    assert got.question is None, got.question
    return [(p.intent.task_type, p.intent.project or p.intent.app or p.intent.device) if p.intent else p.text
            for p in got.parts]


@pytest.mark.parametrize("text, expected", [
    ("analyze app-a on my laptop, run the tests and report errors.",
     [(T.PROJECT_ANALYSIS, "app-a"), (T.RUN_TESTS, "app-a")]),
    ("run the tests of app-a, fix them and email me the apk",
     [(T.RUN_TESTS, "app-a"), (T.FIX_ERRORS, "app-a"), "email me the apk"]),
    ("fix them and then run the tests in shop", [(T.FIX_ERRORS, "shop"), (T.RUN_TESTS, "shop")]),
    ("fix the errors and warnings in shop", [(T.FIX_ERRORS, "shop")]),
    ("run the tests of app-a and shop", [(T.RUN_TESTS, "app-a"), (T.RUN_TESTS, "shop")]),
    ("status of laptop and gpu-pc", [(T.STATUS_CHECK, "lap"), (T.STATUS_CHECK, "gpu")]),
    ("run the tests of rock and roll", [(T.RUN_TESTS, "rock and roll")]),
    ("build app-a and start it", ["build app-a", (T.RUN_APP, "app-a")]),
    ("start shop, then open firefox", [(T.RUN_APP, "shop"), (T.OPEN_APP, "firefox")]),
    ("open firefox and vlc", [(T.OPEN_APP, "firefox"), "vlc"]),
    ("app-a tests run pannu apram firefox open pannu", [(T.RUN_TESTS, "app-a"), (T.OPEN_APP, "firefox")]),
    ("remember that I like tea and coffee", [(T.MEMORY_STORE, None)]),
])
def test_a_message_becomes_its_parts_in_order(text, expected):
    assert parts(text) == expected


def test_fix_them_and_run_the_application():
    assert parts("fix them and run the application", ONE) == [(T.FIX_ERRORS, "app-a"), (T.RUN_APP, "app-a")]


@pytest.mark.parametrize("text, asks", [
    ("fix them and run the application", "Which project"),
    ("test app-a and run firefox", "Which app or project"),  # never app-a, which was not meant
    ("fix app-a and run the tests of nope", "nope"),
    ("don't run the tests of app-a and fix it", "not to do something"),
    ("run the tests of app-a but first stop the app and open firefox", "not to do something"),
    ("remember tea and run the tests of app-a", "separately"),
    (" and ".join(["run the tests of app-a"] * (MAX_PARTS + 1)), "at most"),
])
def test_unclear_messages_are_asked_about_and_nothing_starts(text, asks):
    world = FakeWorld([FIXED] * 9)
    world.offers = lambda: _offers(["app-a", "shop"])
    run = handle(world, text)
    assert run.state == "needs_input" and asks in run.reply
    assert world.calls == [] and all(p["status"] != "done" for p in run.parts)


async def _offers(projects):
    tools = ["run_project_command", "inspect_project", "open_application", "start_fix", "finish_fix"]
    return [offer("me", tools=tools), offer("gpu", projects, tools=tools)]


class World(FakeWorld):
    """Records what was started, and starts apps that keep running."""

    async def execute(self, device_id, tool, arguments, **kw):
        if tool == "run_project_command" and arguments["purpose"] == "run":
            self.calls.append((device_id, "start", arguments.get("workspace")))
            return {"success": True, "result": {"running": True, "pid": 7, "command": "python3 main.py"}}
        if tool == "finish_fix":
            self.calls.append((device_id, "finish", arguments))
        return await super().execute(device_id, tool, arguments, **kw)


def handle(world, text):
    return asyncio.run(PlanRunner(world, IntentRouter()).handle(text))


# One sentence per kind of request, and things JARVIS cannot do.
SAYINGS = {
    T.RUN_TESTS: "run the tests of app-a", T.FIX_ERRORS: "fix app-a", T.RUN_APP: "start app-a",
    T.PROJECT_ANALYSIS: "analyze app-a", T.OPEN_APP: "open firefox", T.STATUS_CHECK: "check the battery of me",
    T.MEMORY_QUERY: "what do you remember about tea", None: "email the results to Priya", "": "deploy it to the server",
}
JOINERS = [" and ", ", ", " then ", " apram ", ". ", ", and then "]


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("online", [True, False])
def test_no_requested_step_can_be_dropped_silently(approve, online):
    """Every ordered pair and triple of requests, with work that succeeds, is refused, or has to wait."""
    count = 0
    for size in (2, 3):
        for kinds in itertools.permutations(SAYINGS, size):
            if not any(kinds) or kinds[0] == T.MEMORY_QUERY:  # a question first is answered as a question
                continue
            said = [SAYINGS[k] for k in kinds]
            text = JOINERS[count % len(JOINERS)].join(said)
            count += 1
            world = World([FIXED] * 9, approve=approve, online=online)
            run = handle(world, text)
            assert [p["text"] for p in run.parts] == said, text
            for part, kind in zip(run.parts, kinds, strict=True):
                assert part["task_type"] == (kind.value if kind else None), text
                assert part["status"] in ("done", "failed", "queued", "skipped", "unsupported"), text
                assert part["reply"] and part["text"] in run.reply and part["reply"] in run.reply, text
                assert not (kind in (None, "") and part["status"] == "done"), text
            undone = [p["text"] for p in run.parts if p["status"] != "done"]
            assert (run.state == "done") == (not undone), text
            last = run.reply.split("\n\n")[-1]
            assert not undone or (last.startswith("Not done:") and all(f"“{t}”" in last for t in undone)), text
    assert count > 400


def test_no_word_of_the_message_is_lost_when_it_is_cut():
    joining = set("and then also plus apram".split())
    for kinds in itertools.permutations(SAYINGS.values(), 3):
        for joiner in JOINERS:
            text = joiner.join(kinds)
            got = understand(IntentRouter(), text, V)
            kept = re.findall(r"\w+", " ".join(p.text for p in got.parts) if not got.question else text)
            assert [w for w in re.findall(r"\w+", text) if w not in joining] == [w for w in kept if w not in joining]


def test_a_second_request_without_a_joining_word_is_pointed_out():
    world = World([FIXED])
    run = handle(world, "fix app-a run the app")
    assert run.state == "partial" and "“run”" in run.reply and "did not do that" in run.reply
    assert not [c for c in world.calls if c[1] == "start"]


def test_chat_that_contains_a_command_says_nothing_was_carried_out():
    for text in ("app-a build panni APK anuppu, apram light-a off pannu", "how do I run the tests and fix them?",
                 "don't run the tests of app-a"):
        run = handle(FakeWorld(["Sure."]), text)
        assert run.intent["task_type"] == "chat" and "Nothing was carried out" in run.reply, text
    assert handle(FakeWorld(["Why not?"]), "tell me a joke and another one").reply == "Why not?"


def test_the_app_is_started_from_the_fix_branch_which_is_then_released():
    world = World([FIXED])
    run = handle(world, "fix them and run the application")
    assert run.state == "done" and [p["status"] for p in run.parts] == ["done", "done"]
    assert "1. “fix them”: done." in run.reply and "fixed version from branch jarvis/fix-1" in run.reply
    assert ("gpu", "start", "w") in world.calls  # not the owner's folder, which still has the bug
    finishes = [c[2] for c in world.calls if c[1] == "finish"]
    assert finishes == [{"workspace": "w", "keep": True, "stay": True}, {"workspace": "w", "keep": True}]
    assert run.fixed == {} and run.app_task


def test_a_failed_step_stops_only_what_depends_on_it():
    world = World(["def ("] * 3)
    run = handle(world, "fix app-a, start it and open firefox")
    assert [p["status"] for p in run.parts] == ["failed", "skipped", "done"] and run.state == "partial"
    assert "did not succeed, so I did not start app-a" in run.reply
    assert run.reply.endswith("Not done: “fix app-a”, “start it”.")
    assert not [c for c in world.calls if c[1] == "start"]

    run = handle(World([FIXED]), "run the tests of app-a, fix them and start the app")  # failing tests are the reason
    assert [p["status"] for p in run.parts] == ["failed", "done", "done"]


def test_parts_that_need_unfinished_work_are_not_queued():
    world = World(online=False)
    run = handle(world, "fix app-a and start it")
    assert [p["status"] for p in run.parts] == ["queued", "skipped"] and run.state == "queued"
    assert len(world.submitted) == 1 and "Ask me again when it is finished" in run.reply


def test_cancelling_names_what_was_not_done():
    async def scenario():
        world, run = World([FIXED]), []
        runner = PlanRunner(world, IntentRouter(), on_change=run.append)

        async def hang(*args, **kw):
            await asyncio.sleep(60)
        world.generate = hang
        task = asyncio.create_task(runner.handle("fix app-a and start it"))
        await until(lambda: run and run[-1].models)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert run[-1].state == "cancelled" and "Not done: “fix app-a”, “start it”" in run[-1].reply
    asyncio.run(scenario())


def test_fix_and_run_between_two_nodes_starts_the_fixed_version(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.jarvis_agent.core.executor.START_SECONDS", 1.5)

    async def scenario():
        folder = project(tmp_path)
        (folder / "main.py").write_text("import time\nfrom calc import add\nprint('sum', add(2, 3), flush=True)\n"
                                        "time.sleep(60)\n")
        git(folder, "add", "-A")
        git(folder, "commit", "-qm", "app")
        phone = node(tmp_path, "phone", ["qwen3:0.6b"])  # too small to write the patch
        gpu = node(tmp_path, "gpu-pc", ["qwen3:4b"], [code(FIXED)])
        await phone.start()
        await gpu.start()
        gpu.add_project(str(folder))
        await pair(phone, gpu)
        before, outputs, execute = snapshot(folder), [], phone.assistant.execute

        async def watch(device_id, tool, arguments, **kw):
            outputs.append(await execute(device_id, tool, arguments, **kw))
            return outputs[-1]
        phone.assistant.execute = watch
        try:
            done, _ = await ask_node(phone, "fix them and run the application")
            assert done.state == "done", done.reply
            (app,) = [o["result"] for o in outputs if (o.get("result") or {}).get("running")]
            assert "sum 5" in app["stdout"]  # the owner's own folder would print -1
            after = snapshot(folder)
            assert {**after, "git": None} == {**before, "git": None}  # every file; only the branch is new

            (space,) = gpu.executor.workspaces._open.values()
            assert Path(space.tree).is_dir()  # the app still runs in it
            assert await phone.mesh.cancel_delegated(done.app_task)
            await until(lambda: not gpu.executor.apps and not Path(space.tree).exists())
            assert git(folder, "show", f"{done.branch}:calc.py") == FIXED  # the branch stays for review
        finally:
            await phone.stop()
            await gpu.stop()
    run_async(scenario(), timeout=60)
