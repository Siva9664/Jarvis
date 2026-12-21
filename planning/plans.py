"""The fixed steps for each kind of request. A model fills in content (a summary, a patch), never the steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from planning.intents import Intent, TaskType

MAX_FIX_ATTEMPTS = 3  # analyze, propose, apply, test again: at most this many times


@dataclass(frozen=True)
class Step:
    name: str
    tool: Optional[str] = None  # runs on the chosen device, through its policy gate
    arguments: Dict[str, Any] = field(default_factory=dict)
    model: Optional[str] = None  # needs a model: the kind of work, see planning.models.NEEDS
    confirm: bool = False  # always asks the owner, whatever the allow-lists say
    optional: bool = False  # the plan goes on without it, and says so
    repeats: bool = False  # part of the bounded retry loop


@dataclass(frozen=True)
class Plan:
    task_type: TaskType
    steps: Tuple[Step, ...]
    max_attempts: int = 1
    queue_as: Tuple[Tuple[str, Dict[str, Any]], ...] = ()  # what to hand over when the device is offline

    @property
    def tools(self) -> List[str]:
        return list(dict.fromkeys(s.tool for s in self.steps if s.tool))

    def describe(self) -> List[str]:
        return [f"[CONFIRM] {s.name}" if s.confirm else s.name for s in self.steps]


LOCATE, REPORT = Step("locate_project"), Step("report")
TEST, RUN = {"purpose": "test"}, {"purpose": "run"}

_TEMPLATES: Dict[TaskType, Plan] = {p.task_type: p for p in (
    Plan(TaskType.STATUS_CHECK, (Step("collect_status"), REPORT)),
    Plan(TaskType.APP_STATUS, (LOCATE, Step("check_app", "app_status"), REPORT)),
    Plan(TaskType.OPEN_APP, (Step("open_app", "open_application"), REPORT)),
    Plan(TaskType.PROJECT_ANALYSIS, (LOCATE, Step("inspect_project", "inspect_project"),
                                     Step("summarize", model="summarize", optional=True), REPORT),
         queue_as=(("inspect_project", {}),)),
    Plan(TaskType.RUN_TESTS, (LOCATE, Step("run_tests", "run_project_command", TEST), REPORT),
         queue_as=(("run_project_command", TEST),)),
    Plan(TaskType.FIX_ERRORS, (
        LOCATE, Step("create_branch", "start_fix"), Step("run_tests", "run_project_command", TEST),
        Step("analyze_failures", "read_project_file", repeats=True),
        Step("propose_patch", model="propose_patch", repeats=True),
        Step("apply_patch", "write_project_file", confirm=True, repeats=True),
        Step("rerun_tests", "run_project_command", TEST, repeats=True),
        Step("keep_or_remove_branch", "finish_fix"), REPORT),
        max_attempts=MAX_FIX_ATTEMPTS, queue_as=(("run_and_fix_project", {}),)),
    Plan(TaskType.RUN_APP, (LOCATE, Step("start_app", "run_project_command", RUN), REPORT),
         queue_as=(("run_project_command", RUN),)),
    Plan(TaskType.LINK_PROJECT, (Step("link_project"), REPORT)),
    Plan(TaskType.MEMORY_STORE, (Step("store_memory"), REPORT)),
    Plan(TaskType.MEMORY_QUERY, (Step("search_memory"), REPORT)),
    Plan(TaskType.CHAT, (Step("answer", model="chat"), REPORT)),
)}


def make_plan(intent: Intent) -> Plan:
    """The same request always gives the same plan."""
    plan = _TEMPLATES[intent.task_type]
    if intent.task_type != TaskType.OPEN_APP:
        return plan
    args = {"app_or_path": intent.app}
    steps = tuple(Step(s.name, s.tool, args) if s.tool else s for s in plan.steps)
    return Plan(plan.task_type, steps, queue_as=(("open_application", args),))
