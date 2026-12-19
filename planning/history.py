""" "Continue yesterday's project": which day is meant, and which project the finished tasks of that day were about.

Only with the task history switched on. Days are the owner's days (their timezone), not those of the device that did
the work. The Tanglish words NEED REVIEW BY A NATIVE SPEAKER (docs/tanglish-review.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, tzinfo
from typing import Any, Dict, List, Optional, Tuple

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
LATELY_DAYS = 30

_WHEN = (r"(?P<when{n}>day before yesterday|yesterday|last night|last week|this week|this morning|today|"
         r"\d{{1,2}} days? ago|(?:last |on )?(?:" + "|".join(DAYS) + r")|"
         r"mun?thaa?ne?th?u|ne(?:t|th|tt|tth)h?[ru]u?|நேற்று)")
_LAST = r"(?P<last{n}>last|latest|previous|recent)"
_REFERENCE = re.compile("|".join((
    r"(?:the\s+|my\s+)?(?:" + _WHEN.format(n=1) + r"(?:'s|’s|s|oda)?|" + _LAST.format(n=1) + r")\s+(?:project|work|task)\b",
    r"(?:the\s+|my\s+)?(?:project|work|one|task|what)\s+(?:(?:that|which)\s+)?(?:i|we)\s+(?:(?:was|were)\s+)?"
    r"(?:work(?:ed|ing)\s+on|did|fixed|ran|tested|started)\s+(?:" + _WHEN.format(n=2) + r"|" + _LAST.format(n=2) + r")",
    r"(?:the\s+|my\s+)?(?:project|work|task)\s+(?:of|from)\s+" + _WHEN.format(n=3),
    r"(?:from\s+)?(?:where|what)\s+(?:i|we)\s+(?:left\s+off|stopped)(?:\s+" + _WHEN.format(n=4) + r")?",
)), re.I)
_GO_ON = (r"(?:continue|resume|carry\s+on|go\s+on|keep\s+(?:working|going)|pick\s+up|take\s+up)"
          r"(?:\s+(?:with|on|from))?")
_CONTINUE = re.compile(r"^\s*(?:(?:please|let'?s|can you|could you)\s+)?" + _GO_ON + r"\s+$", re.I)
_CONTINUE_AFTER = re.compile(r"^\s*(?:(?:ah?|va)\s+)?(?:continue|resume)\s+(?:pann?u(?:nga)?|panlaam|pann?alaa?m)\b", re.I)
_JOIN = re.compile(r"^(?:\s*[,.;:!?&]+|\s+(?:and|then|apram|appuram)\b)+\s*", re.I)


@dataclass
class Reference:
    """What a message says about earlier work."""
    when: Optional[str]  # None: whatever came last
    rest: str  # the message with PLACE where the project was meant, or only what follows "continue ..."
    only_continue: bool  # nothing is said about what to do with it


PLACE = "\0"


def find_reference(text: str) -> Optional[Reference]:
    found = _REFERENCE.search(text)
    if not found or re.match(r"\s*(?:please\s+)?(?:remember|note)\b", text, re.I):
        return None
    when = next((v for k, v in found.groupdict().items() if k.startswith("when") and v), None)
    before, after = text[:found.start()], text[found.end():]
    verb_after = _CONTINUE_AFTER.match(after)
    after = after if re.search(r"\w", after) else ""
    if _CONTINUE.match(before) or (verb_after and not before.strip()):
        after = _JOIN.sub("", after[verb_after.end():] if verb_after else after)
        return Reference(when, after.strip(), not re.search(r"\w", after))
    return Reference(when, f"{before}{PLACE}{after}", False)


def period(when: Optional[str], now: datetime) -> Tuple[datetime, datetime]:
    """[start, end) in the owner's timezone, which `now` carries."""
    zone, today = now.tzinfo, now.date()

    def at(day: date, hour: int = 0) -> datetime:
        return datetime.combine(day, time(hour), zone)

    def day(ago: int) -> Tuple[datetime, datetime]:
        return at(today - timedelta(days=ago)), at(today - timedelta(days=ago - 1))

    word = re.sub(r"\s+", " ", (when or "").lower()).strip()
    weekday = next((i for i, d in enumerate(DAYS) if word.endswith(d)), None)
    if not word:
        return at(today - timedelta(days=LATELY_DAYS)), at(today + timedelta(days=1))
    if weekday is not None:
        return day((today.weekday() - weekday) % 7 or 7)
    if word == "today":
        return day(0)
    if word == "this morning":
        return at(today, 4), at(today, 12)
    if word == "last night":
        return at(today - timedelta(days=1), 18), at(today, 4)
    if word.endswith("week"):
        monday = today - timedelta(days=today.weekday() + (7 if word.startswith("last") else 0))
        return at(monday), at(monday + timedelta(days=7))
    if word.endswith("ago"):
        return day(int(word.split()[0]))
    return day(2 if word.startswith(("day before", "mun")) else 1)


@dataclass
class Past:
    """What the history knows about the time the owner means."""
    on: bool  # the owner switched the history on
    tasks: List[Dict[str, Any]] = field(default_factory=list)  # newest first: project, device_id, device, task_type, state

    def projects(self) -> List[str]:
        return list(dict.fromkeys(t["project"] for t in self.tasks))

    @staticmethod
    def told(task: Dict[str, Any]) -> str:
        return str(task.get("told") or "")


AGAIN = {"fix_errors": "fix the errors in {}", "run_tests": "run the tests of {}", "run_app": "start {}",
         "project_analysis": "analyze {}", "app_status": "is {} running?"}
DID = {"fix_errors": "fixing its errors", "run_tests": "running its tests", "run_app": "starting it",
       "project_analysis": "looking at it", "app_status": "checking whether it runs"}


def describe(task: Dict[str, Any], zone: Optional[tzinfo]) -> str:
    """One finished task in a sentence, built from what was recorded."""
    at = datetime.fromtimestamp(task["finished_at"], zone).strftime("%d %b %Y, %H:%M")
    what = DID.get(task["task_type"], task["task_type"].replace("_", " "))
    return f"{at}: {task['project']} on {task['device']}, {what}: {'succeeded' if task['state'] == 'done' else 'failed'}"
