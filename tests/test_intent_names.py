"""Wake phrases, project names said in part or misspelt, and Tanglish commands."""

import asyncio
from pathlib import Path

import pytest

from planning import IntentRouter, TaskType, Vocabulary, tanglish, understand
from planning.intents import choose, strip_wake
from planning.names import match_partial
from tests.test_assistant import FIXED, node, project
from tests.test_assistant import ask as ask_node
from tests.test_mesh import run as run_async
from tests.test_mesh_resilience import until

T = TaskType
DEVICES = {"me": "phone", "lap": "laptop", "gpu": "GPU-PC (Linux)"}
V = Vocabulary(["app-a", "AI_CLUB_WEBSITE", "timetable-scheduler"], DEVICES, "me")
TWO = Vocabulary([*V.projects, "AI_CLUB_SERVER"], DEVICES, "me")


def meaning(text, vocabulary=V):
    got = understand(IntentRouter(), text, vocabulary)
    assert got.question is None, got.question
    return [(p.intent.task_type, p.intent.project or p.intent.app or DEVICES.get(p.intent.device)) for p in got.parts]


# --- wake phrases ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("before", ["hey jarvis ", "Hey Jarvis, ", "jarvis, ", "JARVIS: ", "ok jarvis ", "jarvis ",
                                    "Hey Jarvis. Jarvis, ", "ஜார்விஸ், "])
@pytest.mark.parametrize("said, expected", [
    ("run the tests of app-a", [(T.RUN_TESTS, "app-a")]),
    ("open firefox", [(T.OPEN_APP, "firefox")]),
    ("remember that I like tea", [(T.MEMORY_STORE, None)]),
    ("app-a fix pannu", [(T.FIX_ERRORS, "app-a")]),
])
def test_wake_phrases_are_removed_before_classifying(before, said, expected):
    assert meaning(before + said) == expected
    assert understand(IntentRouter(), before + said, V).text == said


def test_only_a_wake_phrase_is_removed():
    assert strip_wake("open firefox, jarvis!") == "open firefox"
    assert strip_wake("remember that jarvis is great") == "remember that jarvis is great"
    assert meaning("remember that jarvis, the app, is great") == [(T.MEMORY_STORE, None)]
    assert understand(IntentRouter(), "hey jarvis", V).parts[0].intent.task_type == T.CHAT
    assert IntentRouter().recognize("hey jarvis don't run the tests", V).task_type == T.CHAT
    own = Vocabulary(["jarvis", "shop"], DEVICES, "me")
    assert meaning("jarvis tests run pannu", own) == [(T.RUN_TESTS, "jarvis")]  # the project of that name
    assert meaning("hey jarvis, run the tests of jarvis", own) == [(T.RUN_TESTS, "jarvis")]


# --- names ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("run the tests of the AI club project", [(T.RUN_TESTS, "AI_CLUB_WEBSITE")]),
    ("fix aiclub", [(T.FIX_ERRORS, "AI_CLUB_WEBSITE")]),
    ("analyze the timetabel", [(T.PROJECT_ANALYSIS, "timetable-scheduler")]),
    ("start scheduler", [(T.RUN_APP, "timetable-scheduler")]),
    ("run the tests of app-a and scheduler", [(T.RUN_TESTS, "app-a"), (T.RUN_TESTS, "timetable-scheduler")]),
    ("Hey Jarvis, open my timetable scheduler and run the backend", [(T.RUN_APP, "timetable-scheduler")]),
    ("Jarvis, en laptop la irukura AI Club project ah open panni errors check pannu",
     [(T.RUN_APP, "AI_CLUB_WEBSITE"), (T.RUN_TESTS, "AI_CLUB_WEBSITE")]),
    ("check the timetable scheduler for errors", [(T.RUN_TESTS, "timetable-scheduler")]),
    ("open vs code", [(T.OPEN_APP, "code")]),
])
def test_projects_are_found_by_part_of_their_name(text, expected):
    assert meaning(text) == expected


@pytest.mark.parametrize("text, choices", [
    ("fix the AI club project", ["AI_CLUB_SERVER", "AI_CLUB_WEBSITE"]),
    ("run the tests of club and start it", ["AI_CLUB_SERVER", "AI_CLUB_WEBSITE"]),
    ("ai club tests run pannu", ["AI_CLUB_SERVER", "AI_CLUB_WEBSITE"]),
    ("test app-a timetable-scheduler", ["app-a", "timetable-scheduler"]),
])
def test_several_fitting_projects_are_a_question_never_a_guess(text, choices):
    got = understand(IntentRouter(), text, TWO)
    assert got.choices == choices and all(c in got.question for c in choices)
    chosen = Vocabulary(TWO.projects, DEVICES, "me", chosen=choices[1])
    got = understand(IntentRouter(), text, chosen)
    assert got.question is None and {p.intent.project for p in got.parts} == {choices[1]}


def test_a_word_that_tells_them_apart_is_enough():
    assert meaning("fix the AI club server", TWO) == [(T.FIX_ERRORS, "AI_CLUB_SERVER")]
    assert meaning("run the tests of the club website", TWO) == [(T.RUN_TESTS, "AI_CLUB_WEBSITE")]


def test_a_weak_resemblance_or_an_unknown_name_is_asked_about():
    weak = understand(IntentRouter(), "fix the chess club", V)
    assert weak.question == "I don't know a project called 'chess club'. Do you mean AI_CLUB_WEBSITE? " \
                            "I also know app-a, timetable-scheduler."
    for text in ("run the tests of nope", "nope tests run pannu", "nope fix pannu"):
        for vocabulary in (V, Vocabulary(["app-a"], DEVICES, "me")):  # also when there is only one project
            got = understand(IntentRouter(), text, vocabulary)
            assert "called 'nope'" in got.question, text
    assert match_partial("stop", ["shop"], set()).project is None


def test_a_project_name_does_not_hide_an_application():
    themed = Vocabulary(["firefox-theme", "shop"], DEVICES, "me")
    assert meaning("open firefox", themed) == [(T.OPEN_APP, "firefox")]
    assert meaning("run the tests of firefox theme", themed) == [(T.RUN_TESTS, "firefox-theme")]


def test_a_device_can_be_named_in_part_when_only_one_fits():
    homes = Vocabulary(["shop"], {"a": "priya-laptop", "b": "gpu-pc"}, "b")
    assert IntentRouter().recognize("run the tests of shop on my laptop", homes).device == "a"
    homes.devices["c"] = "old-laptop"
    assert IntentRouter().recognize("run the tests of shop on my laptop", homes).device is None


def test_the_answer_to_which_project_continues_the_request(tmp_path):
    async def scenario():
        phone = node(tmp_path, "phone", ["qwen3:0.6b"])
        await phone.start()
        for name in ("AI_CLUB_SERVER", "AI_CLUB_WEBSITE"):
            folder = project(tmp_path, name)
            (folder / "calc.py").write_text(FIXED)
            phone.add_project(str(folder))
        try:
            asked, approvals = await ask_node(phone, "hey jarvis, run the tests of the ai club project")
            assert asked.state == "needs_input" and asked.choices == ["AI_CLUB_SERVER", "AI_CLUB_WEBSITE"]
            assert approvals == []
            done, approvals = await ask_node(phone, "the website one")
            assert done.state == "done" and done.intent["project"] == "AI_CLUB_WEBSITE", done.reply
            assert Path(approvals[0]["payload"]["cwd"]).name == "AI_CLUB_WEBSITE"
            # with no open question the same words are conversation, not an order
            later, approvals = await ask_node(phone, "the website one")
            assert later.intent["task_type"] == "chat" and approvals == []
        finally:
            await phone.stop()
    run_async(scenario(), timeout=40)


def test_short_answers():
    both = ["AI_CLUB_SERVER", "AI_CLUB_WEBSITE"]
    assert choose("server", both) == choose("the server one please", both) == "AI_CLUB_SERVER"
    for unclear in ("yes", "ai club", "no", "not the server", "both", "what is the server?", "hello"):
        assert choose(unclear, both) is None, unclear
    assert choose("yes", both[:1]) == choose("aama", both[:1]) == both[0] and choose("no", both[:1]) is None


def test_names_remembered_from_an_offline_device_are_matched_too(tmp_path):
    async def scenario():
        from tests.test_assistant import pair
        phone, gpu = node(tmp_path, "phone", ["qwen3:0.6b"]), node(tmp_path, "gpu-pc", ["qwen3:0.6b"])
        await phone.start()
        await gpu.start()
        await pair(phone, gpu)
        gpu_id = gpu.identity.device_id
        phone._on_advert(gpu_id, {"projects": ["AI_CLUB_WEBSITE"]})
        await until(lambda: phone.remembered_capabilities(gpu_id)["projects"])
        await gpu.stop()
        try:
            while phone.mesh.is_connected(gpu.identity.device_id):
                await asyncio.sleep(0.02)
            phone.mesh.remote_capabilities.clear()
            got, _ = await ask_node(phone, "run the tests of the ai club project")
            assert got.intent["project"] == "AI_CLUB_WEBSITE" and got.state in ("queued", "failed")
        finally:
            await phone.stop()
    run_async(scenario(), timeout=40)


# --- Tanglish ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("said, task_type, name", tanglish.EXAMPLES)
def test_tanglish_examples(said, task_type, name):
    assert meaning(said) == [(T(task_type), name)]
    assert meaning("jarvis, " + said) == [(T(task_type), name)]


@pytest.mark.parametrize("said", tanglish.NOT_REQUESTS)
def test_tanglish_refusals_and_questions_start_nothing(said):
    assert understand(IntentRouter(), said, V).parts[0].intent.task_type == T.CHAT


def test_every_main_task_type_has_tanglish_examples():
    assert {t for _, t, _ in tanglish.EXAMPLES} == {"run_app", "app_status", "open_app", "status_check", "run_tests", "fix_errors"}


def test_the_tanglish_list_is_marked_for_review_and_complete():
    sheet = (Path(__file__).parent.parent / "docs" / "tanglish-review.md").read_text()
    if tanglish.REVIEWED is None:
        assert "NEEDS NATIVE-SPEAKER REVIEW" in tanglish.__doc__ and "Needs native-speaker review" in sheet
    for said in [e[0] for e in tanglish.EXAMPLES] + list(tanglish.NOT_REQUESTS):
        assert f"| {said} |" in sheet, said
