"""From what the owner said to what was really done, in separate steps:

    intents    what kind of request is this, and about what (rules first, a small model may only classify)
    requests   several things in one message: each becomes its own part, none is dropped
    plans      the fixed steps for that kind of request
    scheduler  which device runs them, with the reason
    models     which model writes the content a step needs, with the reason
    runner     carries the plan out, retries within limits, and reports only what was verified

No model ever chooses the steps, the tools, the device or the permissions.
"""

from planning.intents import Intent, IntentRouter, TaskType, Vocabulary
from planning.models import ModelChoice, ModelNeed, ModelOption, choose_model
from planning.plans import Plan, Step, make_plan
from planning.requests import Part, Request, understand
from planning.runner import PlanRunner, Run
from planning.scheduler import Schedule, choose_device

__all__ = ["Intent", "IntentRouter", "ModelChoice", "ModelNeed", "ModelOption", "Part", "Plan", "PlanRunner",
           "Request", "Run", "Schedule", "Step", "TaskType", "Vocabulary", "choose_device", "choose_model", "make_plan",
           "understand"]
