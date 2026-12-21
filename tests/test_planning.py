"""Intents, plans, device choice, model choice and the runner, with a fake world: no network, no real model."""

import asyncio

import pytest

from agent.jarvis_agent.coding.patching import extract_code, failure_files, failure_tests, patch_problem
from intelligence.verified import KINDS
from mesh.selection import Offer
from planning import IntentRouter, PlanRunner, TaskType, Vocabulary, choose_device, choose_model, make_plan
from planning.history import Past
from planning.intents import Intent
from planning.models import NEEDS, ModelOption, params_b
from planning.plans import MAX_FIX_ATTEMPTS
from planning.runner import Unreachable, claims_action, judge_tests

T = TaskType
VOCAB = Vocabulary(["app-a", "shop"], {"me": "phone", "gpu": "GPU-PC (Linux)", "lap": "laptop"}, "me")


# --- intents ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, task_type, project, app, device", [
    ("run the tests of app-a", T.RUN_TESTS, "app-a", None, None),
    ("Run tests for App A on the gpu-pc", T.RUN_TESTS, "app-a", None, "gpu"),
    ("app-a tests run pannu", T.RUN_TESTS, "app-a", None, None),
    ("app-a டெஸ்ட் ஓட்டு", T.RUN_TESTS, "app-a", None, None),
    ("fix the failing tests in shop", T.FIX_ERRORS, "shop", None, None),
    ("debug app-a", T.FIX_ERRORS, "app-a", None, None),
    ("shop error fix pannu", T.FIX_ERRORS, "shop", None, None),
    ("analyze app-a", T.PROJECT_ANALYSIS, "app-a", None, None),
    ("give me an overview of shop", T.PROJECT_ANALYSIS, "shop", None, None),
    ("start app-a", T.RUN_APP, "app-a", None, None),
    ("open firefox", T.OPEN_APP, None, "firefox", None),
    ("launch vlc on laptop", T.OPEN_APP, None, "vlc", "lap"),
    ("firefox open pannu", T.OPEN_APP, None, "firefox", None),
    ("what is the battery of the laptop?", T.STATUS_CHECK, None, None, "lap"),
    ("which devices are online?", T.STATUS_CHECK, None, None, None),
    ("remember that my locker is number 12", T.MEMORY_STORE, None, None, None),
    ("what do you remember about my locker?", T.MEMORY_QUERY, None, None, None),
    ("tell me a joke", T.CHAT, None, None, None),
    ("how do I run the tests of app-a?", T.CHAT, None, None, None),
    ("don't run the tests of app-a", T.CHAT, None, None, None),
    ("app-a tests run panna vendaam", T.CHAT, None, None, None),
])
def test_rules_recognise_requests(text, task_type, project, app, device):
    intent = IntentRouter().recognize(text, VOCAB)
    assert (intent.task_type, intent.project, intent.app, intent.device) == (task_type, project, app, device)
    assert intent.question is None


def test_memory_text_is_taken_from_the_message():
    router = IntentRouter()
    assert router.recognize("Remember that my locker is 12", VOCAB).content == "my locker is 12"
    assert "locker" in router.recognize("what do you remember about my locker?", VOCAB).content
    assert router.recognize("remember", VOCAB).question


def test_unknown_or_missing_project_is_asked_never_guessed():
    router = IntentRouter()
    assert "nope" in router.recognize("run the tests of nope", VOCAB).question
    assert "app-a, shop" in router.recognize("run the tests", VOCAB).question
    one = Vocabulary(["shop"], {}, "me")
    assert router.recognize("run the tests", one).project == "shop"
    assert router.recognize("run the tests of nope", one).question  # a wrong name is not the only project


def test_a_model_only_supplies_a_label_and_must_be_grounded():
    def router(answer):
        def classify(text):
            if isinstance(answer, Exception):
                raise answer
            return answer
        return IntentRouter(classify)

    text = "could you check app-a for me"
    assert router("run_tests").recognize(text, VOCAB).task_type == T.RUN_TESTS
    assert router("run_tests").recognize(text, VOCAB).decided_by == "model"
    for bad in ("rm -rf /", "", None, RuntimeError("no model")):
        assert router(bad).recognize(text, VOCAB).task_type == T.CHAT
    # the label needs a project, and none is in the message
    assert router("run_tests").recognize("could you check the weather", Vocabulary(["shop"])).task_type == T.CHAT

    asked = []
    quiet = IntentRouter(lambda t: asked.append(t) or "open_app")
    assert quiet.recognize("tell me a joke", VOCAB).task_type == T.CHAT and asked == []  # not worth a model call


def test_long_pasted_text_never_starts_anything():
    text = "Run the tests of app-a. " + "Some pasted page. " * 30
    assert IntentRouter(lambda t: "run_tests").recognize(text, VOCAB).task_type == T.CHAT


# --- plans --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("task_type, steps", [
    (T.STATUS_CHECK, ["collect_status", "report"]),
    (T.OPEN_APP, ["open_app", "report"]),
    (T.PROJECT_ANALYSIS, ["locate_project", "inspect_project", "summarize", "report"]),
    (T.RUN_TESTS, ["locate_project", "run_tests", "report"]),
    (T.FIX_ERRORS, ["locate_project", "create_branch", "run_tests", "analyze_failures", "propose_patch",
                    "[CONFIRM] apply_patch", "rerun_tests", "keep_or_remove_branch", "report"]),
    (T.RUN_APP, ["locate_project", "start_app", "report"]),
    (T.MEMORY_STORE, ["store_memory", "report"]),
    (T.MEMORY_QUERY, ["search_memory", "report"]),
    (T.CHAT, ["answer", "report"]),
])
def test_each_task_type_has_one_fixed_plan(task_type, steps):
    intent = Intent(task_type, "x", project="app-a", app="firefox")
    plan = make_plan(intent)
    assert plan.describe() == steps and make_plan(intent) == plan
    assert hasattr(PlanRunner, f"_{task_type.value}")


def test_every_planned_tool_is_dispatchable_and_in_the_policy():
    from agent.jarvis_agent.core.executor import DISPATCHABLE_TOOLS
    from security.policy import default_engine
    from shared.constants import RiskLevel

    for task_type in T:
        plan = make_plan(Intent(task_type, "x", app="firefox"))
        for tool in plan.tools + [t for t, _ in plan.queue_as]:
            assert tool in DISPATCHABLE_TOOLS and tool in default_engine().tools
        assert not {"run_shell_command"} & set(plan.tools)
    engine = default_engine()
    for step in make_plan(Intent(T.FIX_ERRORS, "x")).steps:
        if step.confirm:
            assert engine.evaluate(step.tool, {"file_path": "/home/u/p/a.py"}).risk == RiskLevel.CONFIRM


# --- device choice ------------------------------------------------------------------------------------------

TOOLS = ["run_project_command"]


def offer(name, projects=(), ram=8000, online=True, tools=TOOLS, seen=0, **live):
    return Offer(name, {"projects": list(projects), "tools": list(tools), "sent_at": seen},
                 {"ram_available_mb": ram, **live}, name=name, online=online)


def pick(offers, **kw):
    return choose_device(offers, tools=TOOLS, project="app-a", **kw)


def test_the_device_with_the_project_is_chosen_and_the_others_are_explained():
    got = pick([offer("phone"), offer("gpu", ["app-a"]), offer("lap", ["shop"], ram=60000)])
    assert (got.action, got.device_id) == ("run", "gpu") and "it has app-a" in got.reason
    assert got.considered["phone"] == "does not have app-a" and "suitable" in got.considered["gpu"]


def test_project_on_an_offline_device_is_queued_or_refused_with_the_reason():
    offers = [offer("phone"), offer("gpu", ["app-a"], online=False)]
    got = pick(offers, can_queue=True)
    assert (got.action, got.device_id) == ("queue", "gpu") and "offline" in got.reason
    assert pick(offers).action == "refuse" and "gpu is offline" in pick(offers).reason
    online_copy = offers + [offer("lap", ["app-a"])]
    assert pick(online_copy, can_queue=True).device_id == "lap"  # a reachable copy is better than waiting
    two = [offer("a", ["app-a"], online=False, seen=1), offer("b", ["app-a"], online=False, seen=9)]
    assert pick(two, can_queue=True).device_id == "b"


def test_low_battery_is_avoided_unless_the_owner_named_the_device():
    weak = offer("lap", ["app-a"], battery_percent=9, on_ac_power=False)
    assert pick([weak, offer("gpu", ["app-a"], ram=1000)]).device_id == "gpu"
    alone = pick([weak])
    assert alone.action == "refuse" and "battery at 9%" in alone.reason
    assert pick([weak], named="lap").action == "run"
    assert pick([offer("lap", ["app-a"], battery_percent=9, on_ac_power=True)]).action == "run"


def test_named_device_is_never_replaced_by_another():
    offers = [offer("gpu", ["app-a"]), offer("lap")]
    got = pick(offers, named="lap")
    assert got.action == "refuse" and "lap does not have" in got.reason
    assert pick(offers, named="other").action == "refuse"


def test_unknown_project_stopped_device_and_missing_tool_are_refused():
    assert "No known device has" in pick([offer("gpu")]).reason
    assert "emergency stop" in pick([offer("gpu", ["app-a"], estop=True)]).reason
    assert "cannot run" in pick([offer("gpu", ["app-a"], tools=[])]).reason


def test_the_same_situation_always_gives_the_same_choice():
    offers = [offer("b", ["app-a"]), offer("a", ["app-a"]), offer("c", ["app-a"], running_tasks=2)]
    assert {pick(order).device_id for order in (offers, offers[::-1], offers[1:] + offers[:1])} == {"a"}


# --- model choice -------------------------------------------------------------------------------------------

def option(device, model, **kw):
    fields = {"local": device == "me", "owner_device": True, "free_ram_mb": 8000, "tasks": list(KINDS), **kw}
    return ModelOption(device, model, **fields)


def chosen(kind, options, **kw):
    got = choose_model(kind, options, **kw)
    return got.option and (got.option.device_id, got.option.model)


def test_model_size_is_read_from_the_name():
    assert params_b("ollama:qwen3:4b") == 4 and params_b("ollama:qwen3.5:0.8b") == 0.8
    assert params_b("gguf:/m/SmolLM2-135M-Instruct-Q4_K_M.gguf") == 0.135
    assert params_b("ollama:mystery") is None


def test_a_model_is_used_only_for_what_it_passed_on_that_device():
    new = option("me", "ollama:qwen3:4b", tasks=None)
    assert "not checked on that device yet" in choose_model("chat", [new]).reason
    talker = option("me", "ollama:qwen3:4b", tasks=["chat"])
    assert chosen("chat", [talker]) and "did not pass the check for propose patch" in choose_model("propose_patch", [talker]).reason
    assert chosen("propose_patch", [talker, option("gpu", "ollama:qwen3:8b", gpu_mb=16000)]) == ("gpu", "ollama:qwen3:8b")
    assert chosen("classify_tamil", [option("me", "ollama:qwen3:0.6b", tasks=["classify"])]) is None


def test_small_models_classify_and_chat_but_write_no_code():
    tiny = option("me", "ollama:qwen3:0.6b")
    assert chosen("classify", [tiny]) == chosen("chat", [tiny]) == ("me", "ollama:qwen3:0.6b")
    for kind in ("summarize", "propose_patch"):  # however well it did in the short check
        got = choose_model(kind, [tiny, option("me", "ollama:mystery")])
        assert got.option is None and "0.6B is too small" in got.reason and "size is unknown" in got.reason
        assert got.reason.startswith("This device can't, and no stronger paired device is online to ")
    assert chosen("propose_patch", [option("me", "gguf:/m/jarvis.gguf", size_b=4.0)])  # the device knows its size


def test_heavy_work_avoids_an_empty_battery_when_there_is_a_choice():
    low = option("gpu", "ollama:qwen3:14b", gpu_mb=16000, low_battery=True)
    assert chosen("propose_patch", [low, option("me", "ollama:qwen3:4b")]) == ("me", "ollama:qwen3:4b")
    assert chosen("propose_patch", [low]) == ("gpu", "ollama:qwen3:14b")
    assert chosen("chat", [low, option("me", "ollama:qwen3:4b")]) == ("gpu", "ollama:qwen3:14b")


def test_only_free_gpu_memory_counts_and_the_owners_choice_goes_first():
    full = option("gpu", "ollama:qwen3:8b", free_ram_mb=2000, ram_mb=6200, gpu_mb=12000, gpu_free_mb=3000)
    assert "needs about 8000 MB, 3000 MB free" in choose_model("propose_patch", [full]).reason
    own, stock = option("me", "gguf:/m/own-4b.gguf", active=True), option("me", "ollama:qwen3:4b-instruct-2507-q4_K_M")
    assert chosen("propose_patch", [stock, own]) == ("me", own.model)
    assert chosen("chat", [option("me", "gguf:/m/own-0.6b.gguf", active=True), stock]) == ("me", stock.model)


def test_light_work_stays_quick_and_hard_work_goes_to_the_capable_device():
    options = [option("me", "ollama:qwen3:0.6b"), option("me", "ollama:qwen3:4b"),
               option("gpu", "ollama:qwen3:14b", gpu_mb=16000, latency_s=0.1)]
    assert chosen("classify", options) == ("me", "ollama:qwen3:0.6b")
    assert chosen("propose_patch", options) == ("gpu", "ollama:qwen3:14b")
    assert chosen("propose_patch", options[:2]) == ("me", "ollama:qwen3:4b")
    assert choose_model("chat", []).option is None


def test_memory_and_measured_speed_rule_models_out():
    big = option("gpu", "ollama:qwen3:8b", free_ram_mb=2000, ram_mb=6200)
    assert "needs about 8000 MB" in choose_model("propose_patch", [big]).reason
    assert chosen("propose_patch", [option("gpu", "ollama:qwen3:8b", free_ram_mb=2000, ram_mb=6200, gpu_mb=12000)])
    assert chosen("propose_patch", [option("gpu", "ollama:qwen3:8b", free_ram_mb=2000, ram_mb=6200, idle_seconds=5)])
    slow = option("gpu", "ollama:qwen3:8b", free_ram_mb=9000, tokens_per_second=0.5)
    quick = option("me", "ollama:qwen3:4b", tokens_per_second=12)
    assert "would take about" in choose_model("propose_patch", [slow]).reason
    assert chosen("propose_patch", [slow, quick]) == ("me", "ollama:qwen3:4b")


def test_a_loaded_model_does_not_need_its_memory_again():
    """The refusal seen with the real qwen3:4b: 2686 MB were free because the model itself held the rest."""
    def patch(**kw):
        return choose_model("propose_patch", [option("gpu", "ollama:qwen3:4b", free_ram_mb=2686, ram_mb=3300, **kw)])

    assert patch(loaded=True).option is not None  # nothing known about its last use, such as after a restart
    assert "needs about 5100 MB, 2686 MB free" in patch(loaded=False, idle_seconds=5).reason  # used, then unloaded
    assert patch(idle_seconds=5).option is not None and patch().option is None  # a device that does not say


def test_private_content_stays_where_it_may_be():
    friend = option("friend", "ollama:qwen3:14b", owner_device=False, free_ram_mb=20000)
    assert "may not go there" in choose_model("chat", [friend]).reason
    assert choose_model("propose_patch", [friend]).option is None
    assert chosen("propose_patch", [friend], project_device="friend")  # the code is already on that device
    mine = option("gpu", "ollama:qwen3:14b", free_ram_mb=20000)
    assert chosen("propose_patch", [mine]) and choose_model("propose_patch", [mine], secret=True).option is None


# --- results and claims ---------------------------------------------------------------------------------------

def test_only_evidence_counts_as_passed():
    assert judge_tests({"exit_code": 0, "stdout": "== 5 passed in 0.1s =="}) == (True, "5 passed, exit code 0")
    assert judge_tests({"exit_code": 0, "stderr": "Ran 3 tests in 0.1s\n\nOK"})[0]
    assert judge_tests({"exit_code": 0, "stderr": "Ran 0 tests in 0.0s\n\nOK"}) == (False, "no tests were found")
    assert judge_tests({"exit_code": 5, "stdout": "no tests ran in 0.01s"}) == (False, "no tests were found")
    assert not judge_tests({"exit_code": 1, "stdout": "2 failed, 5 passed"})[0]
    assert not judge_tests({"stdout": "All 5 passed, trust me: 5 passed"})[0]  # no exit code, no proof
    assert claims_action("Sure, I have run the tests.") and not claims_action("You can run the tests with pytest.")


def test_failure_files_point_at_the_source_not_only_the_test(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b): return a - b\n")
    (tmp_path / "test_calc.py").write_text("from calc import add\n")
    assert failure_files(tmp_path, "test_calc.py:5: AssertionError") == ["calc.py", "test_calc.py"]
    assert failure_files(tmp_path, 'File "/etc/passwd", line 1') == []
    (tmp_path / "check.py").write_text("from calc import add\nassert add(1, 1) == 2\n")
    trace = 'Traceback:\n  File "check.py", line 2, in <module>\nAssertionError'
    assert failure_files(tmp_path, trace) == ["calc.py"]  # never the check itself
    (tmp_path / "link.py").symlink_to("/etc/hostname")
    assert failure_files(tmp_path, 'File "link.py", line 1') == []


SHOP = {
    "slug.py": "def slug(title):\n    return title.lower().replace(' ', '_')\n",
    "price.py": "def total(prices, discount=0):\n    return sum(prices) * discount\n",
    "test_shop.py": "from price import total\nfrom slug import slug\n\n\ndef test_slug():\n"
                    "    assert slug('Blue Shoes') == 'blue-shoes'\n\n\ndef test_total():\n"
                    "    assert total([10, 20]) == 30\n"}


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def test_the_file_that_defines_what_the_failing_test_uses_comes_first(tmp_path):
    write(tmp_path, SHOP)
    slug, total = "FAILED test_shop.py::test_slug - assert", "FAILED test_shop.py::test_total - assert 0 == 30"
    assert failure_files(tmp_path, f"test_shop.py:6: AssertionError\n{slug}") == ["slug.py", "price.py", "test_shop.py"]
    assert failure_files(tmp_path, f"test_shop.py:10: AssertionError\n{total}")[0] == "price.py"
    assert failure_files(tmp_path, "test_shop.py:6: AssertionError")[0] == "slug.py"  # only the line is known
    assert failure_tests(tmp_path, f"{total}\n{slug}") == {"price.py": ["test_shop.py::test_total"],
                                                           "slug.py": ["test_shop.py::test_slug"]}


@pytest.mark.parametrize("files, output, expected", [
    ({"b.py": "def f(): pass\n", "a.py": "def g(): pass\n",  # the module is imported, not the name
      "test_x.py": "import a\nimport b\ndef test_f():\n    assert b.f()\n"}, "FAILED test_x.py::test_f", "b.py"),
    ({"pkg/__init__.py": "from pkg.inner import f\n", "pkg/inner.py": "def f(): pass\n",  # passed on by a package
      "tests/test_x.py": "from pkg import f\ndef test_f():\n    assert f()\n"}, "FAILED tests/test_x.py::test_f",
     "pkg/inner.py"),
    ({"a.py": "X = 1\n", "b.py": "class B:\n    pass\n",  # used by a fixture and by a helper
      "conftest.py": "import pytest\nfrom b import B\n@pytest.fixture\ndef thing():\n    return B()\n",
      "test_x.py": "import a\ndef test_f(thing):\n    assert thing.size\n"}, "FAILED test_x.py::test_f", "b.py"),
    ({"a.py": "X = 1\n", "b.py": "def f(): pass\n",
      "test_x.py": "from a import X\nfrom b import f\ndef check():\n    return f()\nclass TestAll:\n"
                   "    def test_f(self):\n        assert check()\n"}, "FAILED test_x.py::TestAll::test_f", "b.py"),
    ({"a.py": "X = 1\n", "b.py": "def f(): pass\n",  # unittest
      "test_x.py": "import unittest\nfrom a import X\nfrom b import f\nclass T(unittest.TestCase):\n"
                   "    def test_f(self):\n        self.assertTrue(f())\n"},
     'File "test_x.py", line 6, in test_f\nAssertionError', "b.py"),
    ({"a.py": "def f():\n    from c import g\n    return g()\n", "c.py": "def g(): return 1 / 0\n",
      "test_x.py": "from a import f\ndef test_f():\n    f()\n"},  # the traceback knows better
     "test_x.py:3: \na.py:3: in f\nc.py:1: ZeroDivisionError\nFAILED test_x.py::test_f", "c.py"),
])
def test_names_are_followed_to_their_definition(tmp_path, files, output, expected):
    write(tmp_path, files)
    assert failure_files(tmp_path, output)[0] == expected


def test_the_search_for_a_definition_stays_in_the_project(tmp_path):
    root = tmp_path / "project"
    write(root, {"test_x.py": "from a import f\nfrom pytest import raises\ndef test_f():\n    assert f() and raises\n",
                 "a.py": "from hidden import f\n", "raises.py": "def raises(): pass\n",
                 ".venv/lib.py": "def f(): pass\n", "broken.py": "def (\n"})
    write(tmp_path, {"outside.py": "def f(): pass\n"})
    (root / "link.py").symlink_to(tmp_path / "outside.py")
    output = "FAILED test_x.py::test_f\nFAILED ../outside.py::f\nFAILED gone.py::test_f"
    assert failure_tests(root, output) == {"a.py": ["test_x.py::test_f"]}


def test_unusable_model_answers_are_recognised():
    assert extract_code("Here:\n```python\nx = 1\n```\nDone") == "x = 1\n"
    assert patch_problem("a.py", "x = 1\n", "x = 1") and patch_problem("a.py", "x = 1\n", "def (")
    assert patch_problem("a.py", "x = 1\n" * 200, "x = 1\n") and patch_problem("a.py", "x = 1\n", "x = 2\n") is None


# --- the runner -----------------------------------------------------------------------------------------------

BROKEN, FIXED = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"


class FakeWorld:
    """A project 'app-a' on 'gpu' whose tests pass once calc.py adds correctly."""
    device_id = "me"

    def __init__(self, answers=(), approve=True, models=("ollama:qwen3:4b",), online=True):
        self.code, self.answers, self.approve, self.models, self.online = BROKEN, list(answers), approve, models, online
        self.calls, self.logged, self.submitted, self.lost = [], [], [], 0
        self.dirty, self.open, self.kept = [], False, None

    async def offers(self):
        tools = ["run_project_command", "inspect_project", "read_project_file", "write_project_file", "open_application",
                 "start_fix", "finish_fix"]
        return [offer("me", tools=tools), offer("gpu", ["app-a"], tools=tools, online=self.online)]

    async def execute(self, device_id, tool, arguments, *, project, task_type, origin, task_id):
        self.calls.append((device_id, tool, origin))
        if self.lost:
            self.lost -= 1
            raise Unreachable("link down")
        if tool == "start_fix":
            if self.dirty and not self.approve:
                return {"success": False, "result": {}, "error": "the project has uncommitted changes"}
            self.open = True
            return {"success": True, "result": {"workspace": "w", "branch": "jarvis/fix-1", "included": self.dirty}}
        if tool == "finish_fix":
            self.open, self.kept = False, arguments["keep"]
            return {"success": True, "result": {"unchanged": True, "branch_removed": True, "diff_stat": "calc.py | 2 +-"}}
        assert task_type != "fix_errors" or (self.open and arguments["workspace"] == "w")  # never in the owner's folder
        if tool == "run_project_command":
            if self.code == FIXED:
                return {"success": True, "result": {"exit_code": 0, "stdout": "1 passed"}}
            return {"success": False, "result": {"exit_code": 1, "stdout": "1 failed", "failure": {
                "summary": "assert -1 == 5", "files": ["calc.py", "test_calc.py"]}}}
        if tool == "read_project_file":
            return {"success": True, "result": {"content": self.code, "sha256": "h"}}
        if tool == "write_project_file":
            if not self.approve:
                return {"success": False, "result": {}, "error": "the owner refused"}
            self.code = arguments["content"]
            return {"success": True, "result": {"diff": "-a\n+b"}}
        if tool == "inspect_project":
            return {"success": True, "result": {"type": "python", "files": 2, "file_types": {".py": 2}}}
        return {"success": True, "result": {"message": "firefox is running.", "verified": True}}

    async def submit(self, device_id, steps, *, project, task_type):
        self.submitted.append((device_id, steps, project, task_type))
        return {"task_id": "t-1", "message": f"{device_id} is offline. The task is waiting."}

    async def model_options(self, offers):
        return [option("me", m) for m in self.models]

    async def generate(self, opt, messages, think=None, **limits):
        self.limits = [*getattr(self, "limits", []), limits]
        self.asked = [*getattr(self, "asked", []), (messages[-1]["content"], think)]
        return f"```python\n{self.answers.pop(0)}```"

    async def converse(self, opt, text):
        return self.answers.pop(0)

    async def remember(self, text):
        if "password" in text:
            raise ValueError("contains a credential")
        return text

    async def recall(self, query):
        return []

    async def past(self, when, now):
        return Past(True)

    async def links(self):
        return getattr(self, "known_links", {})

    async def link(self, project, device_id, service):
        self.known_links = {project: {service: device_id}}

    def log(self, event, run_id, detail):
        self.logged.append((event, detail))


def ask(world, text):
    return asyncio.run(PlanRunner(world, IntentRouter()).handle(text))


def names(run):
    return [(s["name"], s["status"]) for s in run.steps]


def test_fix_follows_the_template_and_reports_the_evidence():
    world = FakeWorld([FIXED])
    run = ask(world, "fix app-a")
    assert run.state == "done" and "1 passed, exit code 0" in run.reply and "calc.py" in run.reply
    assert names(run) == [("locate_project", "done"), ("create_branch", "done"), ("run_tests", "failed"),
                          ("analyze_failures", "done"), ("propose_patch", "done"), ("apply_patch", "done"),
                          ("rerun_tests", "done"), ("keep_or_remove_branch", "done")]
    assert world.kept and run.branch == "jarvis/fix-1" and "jarvis/fix-1" in run.reply and "merge it yourself" in run.reply
    assert [c for c in world.calls if c[1] == "write_project_file"] == [("gpu", "write_project_file", "untrusted")]
    assert {e for e, _ in world.logged} == {"plan", "schedule", "model", "plan_result"}


def test_fix_gives_up_after_the_limit_and_removes_the_branch():
    world = FakeWorld([f"def add(a, b):\n    return a * b + {i}\n" for i in range(9)])
    run = ask(world, "fix app-a")
    assert run.state == "failed" and len(world.answers) == 9 - MAX_FIX_ATTEMPTS
    assert "could not fix" in run.reply and "exactly as before" in run.reply and "Fixed" not in run.reply
    assert world.kept is False and run.branch is None


def test_unusable_and_repeated_proposals_are_never_applied():
    world = FakeWorld(["def (", BROKEN, "def (:"])
    run = ask(world, "fix app-a")
    assert run.state == "failed" and "exactly as before" in run.reply and world.kept is False
    assert not [c for c in world.calls if c[1] == "write_project_file"]
    wrong = "def add(a, b):\n    return 0\n"
    world = FakeWorld([wrong, wrong, wrong])
    assert ask(world, "fix app-a").state == "failed"
    assert len([c for c in world.calls if c[1] == "write_project_file"]) == 1


def test_refused_patch_ends_the_plan_without_a_claim():
    run = ask(FakeWorld([FIXED], approve=False), "fix app-a")
    assert run.state == "failed" and "the owner refused" in run.reply and "exactly as before" in run.reply


def test_uncommitted_changes_stop_the_fix_before_anything_runs():
    world = FakeWorld([FIXED], approve=False)
    world.dirty = ["notes.txt"]
    run = ask(world, "fix app-a")
    assert run.state == "failed" and "uncommitted" in run.reply and "I changed nothing" in run.reply
    assert [c[1] for c in world.calls] == ["start_fix"]
    world = FakeWorld([FIXED])
    world.dirty = ["notes.txt"]
    assert "includes your uncommitted notes.txt" in ask(world, "fix app-a").reply


def test_fix_without_a_capable_model_starts_nothing():
    world = FakeWorld(models=["ollama:qwen3:0.6b"])
    run = ask(world, "fix app-a")
    assert run.state == "failed" and "too small" in run.reply and world.calls == []


def test_passing_tests_mean_nothing_is_changed():
    world = FakeWorld()
    world.code = FIXED
    assert "already pass" in ask(world, "fix app-a").reply
    assert "pass (1 passed, exit code 0)" in ask(world, "run the tests of app-a").reply


def test_the_owner_is_told_when_a_command_ran_without_isolation():
    world = FakeWorld()
    world.code = FIXED
    plain = world.execute

    async def execute(*args, **kwargs):
        done = await plain(*args, **kwargs)
        done["result"]["isolation"] = {"mode": "restricted", "warning": "This ran without isolation."}
        return done

    world.execute = execute
    run = ask(world, "run the tests of app-a")
    assert run.reply.endswith("Warning: This ran without isolation.") and run.reply.count("Warning:") == 1


def test_offline_device_gets_the_task_later_and_the_reply_says_nothing_ran():
    world = FakeWorld(online=False)
    run = ask(world, "run the tests of app-a")
    assert run.state == "queued" and run.queued_task == "t-1" and "Nothing has run yet" in run.reply
    assert world.submitted == [("gpu", [("run_project_command", {"purpose": "test"})], "app-a", "run_tests")]
    assert world.calls == []


def test_lost_contact_is_retried_only_for_reading():
    world = FakeWorld()
    world.lost = 2
    assert ask(world, "analyze app-a").state == "done"
    assert [c[1] for c in world.calls] == ["inspect_project"] * 3
    world = FakeWorld()
    world.lost = 1
    run = ask(world, "run the tests of app-a")
    assert run.state == "failed" and "may or may not have run" in run.reply and len(world.calls) == 1


def test_chat_cannot_claim_work_and_private_text_is_not_logged():
    world = FakeWorld(["I have run the tests and they pass."])
    run = ask(world, "tell me something nice")
    assert "Nothing was carried out" in run.reply and world.calls == []
    assert "they pass" not in str(world.logged)
    assert ask(FakeWorld(["Hello!"]), "tell me a joke").reply == "Hello!"


def test_status_memory_and_questions():
    world = FakeWorld(online=False)
    status = ask(world, "which devices are online?").reply
    assert "me: online" in status and "gpu: offline" in status
    assert "Saved" in ask(world, "remember that I like tea").reply
    secret = ask(world, "remember that my password is hunter2")
    assert secret.state == "failed" and "did not store" in secret.reply
    assert "nothing stored" in ask(world, "what do you remember about tea?").reply
    question = ask(FakeWorld(), "run the tests of nope")
    assert question.state == "needs_input" and "nope" in question.reply


def test_a_patched_file_whose_tests_pass_now_is_not_chosen_again():
    """The device lists price.py first both times. Only the failing tests say that it has been repaired."""
    class Shop(FakeWorld):
        done = ()

        async def execute(self, device_id, tool, arguments, **kw):
            if tool == "write_project_file":
                self.done = (*self.done, arguments["path"])
            if tool == "run_project_command" and len(set(self.done)) < 2:
                tests = {"price.py": ["t::total"], "slug.py": ["t::slug"]}
                return {"success": False, "result": {"exit_code": 1, "stdout": "1 failed", "failure": {
                    "summary": "assert", "files": ["price.py", "slug.py"],
                    "tests": {f: t for f, t in tests.items() if f not in self.done}}}}
            if tool == "run_project_command":
                return {"success": True, "result": {"exit_code": 0, "stdout": "2 passed"}}
            return await super().execute(device_id, tool, arguments, **kw)

    world = Shop(answers=["x = 1\n", "x = 2\n"])
    done = ask(world, "fix the failing tests in app-a")
    assert done.state == "done" and world.done == ("price.py", "slug.py"), done.reply
    assert "earlier correction" not in world.asked[1][0]  # that was about the other file
    assert world.asked[0][1] == world.asked[1][1] == NEEDS["propose_patch"].think
    assert world.limits == [{"thinking_tokens": 8192}] * 2  # two suspects: no quick try


def test_the_first_try_is_quick_only_when_one_file_is_suspected():
    world = FakeWorld(answers=["def add(a, b):\n    return 0\n", FIXED])
    ask(world, "fix the failing tests in app-a")
    assert world.limits == [{"thinking_tokens": 8192, "quick_tokens": 512}, {"thinking_tokens": 8192}]


def test_the_instruct_model_writes_the_first_patch_and_the_thinking_model_the_retry():
    instruct, thinker = option("me", "ollama:qwen3:4b-instruct-2507-q4_K_M"), option("me", "ollama:qwen3:4b")
    first, again = (choose_model("propose_patch", [thinker, instruct], retry=r) for r in (False, True))
    assert first.option is instruct and first.release  # both at once may not fit into memory
    assert again.option is thinker and not again.release
    alone = choose_model("propose_patch", [instruct])
    assert alone.option is instruct and not alone.release
    assert choose_model("propose_patch", [instruct], retry=True).option is instruct
    bigger = option("me", "ollama:qwen3:8b", free_ram_mb=16000)
    assert choose_model("propose_patch", [instruct, bigger]).option is bigger  # size still counts most
    world = FakeWorld(answers=["def add(a, b):\n    return 0\n", FIXED], models=[thinker.model, instruct.model])
    assert ask(world, "fix the failing tests in app-a").state == "done"
    assert [limits.get("release") for limits in world.limits] == [1, None]


def test_the_long_context_of_a_patch_counts_as_memory():
    """3.3 GB for the model, but 5.1 GB in use while it writes a patch: with 4 GB free the computer ran out of memory."""
    model = {"model": "ollama:qwen3:4b", "ram_mb": 3300}
    assert "needs about 5100 MB, 4000 MB free" in choose_model("propose_patch", [option("me", free_ram_mb=4000, **model)]).reason
    assert chosen("propose_patch", [option("me", free_ram_mb=5200, **model)])
    assert chosen("propose_patch", [option("me", free_ram_mb=1000, loaded=True, **model)])


def test_a_second_try_for_the_same_file_may_think():
    world = FakeWorld(answers=["def add(a, b):\n    return 0\n", FIXED])
    assert ask(world, "fix the failing tests in app-a").state == "done"
    need = NEEDS["propose_patch"]
    assert [think for _, think in world.asked] == [need.think, need.think_on_retry] and need.think_on_retry is True
    assert "earlier correction" in world.asked[1][0]
