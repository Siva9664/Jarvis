"""What does the owner want? Rules decide; a small model may only pick a label when the rules find nothing.

The result holds a task type and names that exist: a project or device the owner's devices really have, an app named
in the message. A model's answer is used only if it is one of the known labels and the names it needs are in the
message itself, so a model can never invent something to act on.

Understands English, and common Tamil and Tanglish phrasings (written by a developer, not yet reviewed by a native
speaker).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

# Commands are short. Longer text is probably pasted, and pasted text must not be able to start anything.
MAX_COMMAND_CHARS = 300


class TaskType(str, Enum):
    STATUS_CHECK = "status_check"
    OPEN_APP = "open_app"
    PROJECT_ANALYSIS = "project_analysis"
    RUN_TESTS = "run_tests"
    FIX_ERRORS = "fix_errors"
    RUN_APP = "run_app"
    MEMORY_STORE = "memory_store"
    MEMORY_QUERY = "memory_query"
    CHAT = "chat"


NEEDS_PROJECT = {TaskType.PROJECT_ANALYSIS, TaskType.RUN_TESTS, TaskType.FIX_ERRORS, TaskType.RUN_APP}
ACTIONS = set(TaskType) - {TaskType.CHAT}


@dataclass
class Vocabulary:
    """Names that exist right now."""
    projects: List[str] = field(default_factory=list)
    devices: Dict[str, str] = field(default_factory=dict)  # device id -> name
    this_device: str = ""


@dataclass
class Intent:
    task_type: TaskType
    text: str
    project: Optional[str] = None
    app: Optional[str] = None
    device: Optional[str] = None  # device id, when the owner named one
    content: str = ""  # what to remember / look up
    decided_by: str = "rule"  # "rule", "model" or "default"
    question: Optional[str] = None  # what must be asked before anything can be planned


HOW_TO = re.compile(r"^\s*(?:how|why|what(?:'s| is| are| does)? (?!.*\b(?:battery|status|remember)\b)|explain|teach|"
                     r"write|should|is it|epdi|eppadi|yen|எப்படி|ஏன்)\b", re.I)
_NEGATED = re.compile(r"\b(?:don'?t|do not|never|stop|cancel|venda|vendam|vendaam|pannadha|pannatha|pannaadha)\b|"
                      r"வேண்டாம்|பண்ணாதே|செய்யாதே", re.I)
_GO = r"(?:pannu|panu|pannunga|podu|seyyi|பண்ணு|பண்ணுங்க|செய்|போடு)"

# First match wins, so the more specific request comes first.
_RULES: List[Tuple[TaskType, "re.Pattern[str]"]] = [(t, re.compile(p, re.I)) for t, p in (
    (TaskType.MEMORY_QUERY, r"\b(?:what do you (?:remember|know) about|what did i (?:tell|say to) you|do you remember|"
                            r"recall|(?:nyabagam|gnabagam) (?:irukka|iruka))\b|ஞாபகம் இருக்கா|நினைவிருக்கா"),
    (TaskType.MEMORY_STORE, r"^\s*(?:please\s+)?(?:remember|note|keep in mind)\b|"
                            r"\b(?:nyabagam|gnabagam) (?:vechuko|vachuko|vaichuko|vechukko)\b|"
                            r"ஞாபகம் (?:வெச்சுக்கோ|வைத்துக்கொள்)|நினைவில் (?:வை|வைத்துக்கொள்)"),
    (TaskType.FIX_ERRORS, r"\b(?:fix|repair|debug|resolve)\b.*\b(?:errors?|tests?|bugs?|fail\w*|build|crash\w*|project|it)\b|"
                          r"\b(?:errors?|bugs?|tests?)\b.*\b(?:fix|sari)\b|^\s*(?:please\s+)?(?:fix|debug|repair)(?:\s+\S+|\s*$)|"
                          r"(?:எர்ரர்|பிழை|error).*சரி"),
    (TaskType.RUN_TESTS, r"\b(?:run|execute|start|check)\b.*\btests?\b|\btests?\b.*\b(?:run|ottu|" + _GO[3:-1] + r")|"
                         r"^\s*(?:please\s+)?test\s+\S+|(?:டெஸ்ட்|சோதனை).*(?:ஓட்டு|" + _GO[3:-1] + r")"),
    (TaskType.PROJECT_ANALYSIS, r"\b(?:analy[sz]e|summari[sz]e|review|inspect|look (?:at|into|over)|overview of|"
                                r"describe)\b|\b(?:analysis|analyse|analyze)\s+" + _GO + r"|ஆராய்"),
    (TaskType.STATUS_CHECK, r"\b(?:status|battery|free (?:ram|memory|space)|cpu|temperature)\b|"
                            r"\b(?:which|what|are|is)\b.*\b(?:online|offline|reachable|running hot)\b|"
                            r"பேட்டரி|நிலை என்ன"),
    (TaskType.RUN_APP, r"^\s*(?:please\s+)?(?:run|start|launch|execute)\b|\b(?:run|start)\s+" + _GO + r"|ஓட்டு"),
    (TaskType.OPEN_APP, r"^\s*(?:please\s+)?(?:open|launch|start)\b|\bopen\s+" + _GO + r"|திற"),
)]
# Worth asking a small model: the message could be a request, but no rule recognised it.
_MAYBE_COMMAND = re.compile(r"\b(?:run|start|open|launch|test|fix|check|build|remember|status|pannu|panu|podu|seyyi|"
                            r"sari)\b|பண்ணு|செய்|திற|ஓட்டு|சரி", re.I)
_APP = re.compile(r"\b(?:open|launch|start)\s+(?:the\s+|my\s+)?(?P<a>[a-z][\w.+-]{1,39})|"
                  r"(?P<b>[a-z][\w.+-]{1,39})\s+(?:app\s+)?(?:(?:ah?|ai)\s+)?(?:open\b|திற)|(?P<c>[a-z][\w.+-]{1,39})\S*\s+திற", re.I)
_NAMED = re.compile(r"\b(?:for|in|of|project|fix|test|analy[sz]e|run|start|review|summari[sz]e)\s+(?:the\s+|my\s+)?"
                    r"(?:project\s+)?(?P<n>[A-Za-z][\w.-]*)", re.I)
GENERIC_WORDS = {"test", "tests", "error", "errors", "bug", "bugs", "it", "them", "this", "that", "project", "app", "all",
               "failing", "failed", "build", "code", "on", "in", "for", "the", "my", "and", "please", "pannu", "here",
               "python", "unit", "crash", "everything", "now", "again", "application", "program", "server"}
_STORE_WORDS = re.compile(r"^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+(?:that|this))?\s*[:,]?\s*|"
                          r"\s*\b(?:nyabagam|gnabagam) \w+\s*$|\s*ஞாபகம் \S+\s*$|\s*நினைவில் \S+\s*$", re.I)
_QUERY_WORDS = re.compile(r"\b(?:what do you (?:remember|know) about|what did i (?:tell|say to) you(?: about)?|"
                          r"do you remember|recall|(?:nyabagam|gnabagam) \w+)\b|ஞாபகம் இருக்கா|நினைவிருக்கா|[?]", re.I)


def _words(name: str) -> str:
    return re.sub(r"[\s_.-]+", " ", name).strip().lower()


def name_pattern(name: str) -> "re.Pattern[str]":
    """The name as whole words, however its words are joined: app-a, app_a, "App A"."""
    return re.compile(r"(?<![\w])" + r"[\s_.-]+".join(map(re.escape, _words(name).split())) + r"(?![\w])", re.I)


def find_all(text: str, names: Dict[str, str]) -> List[str]:
    """Keys whose name occurs in the text, in the order of the text. A longer name hides a shorter one inside it."""
    found: List[Tuple[int, int, str]] = []
    for key, name in sorted(names.items(), key=lambda kv: -len(kv[1])):
        for match in name_pattern(name).finditer(text) if _words(name) else ():
            if not any(a < match.end() and match.start() < b for a, b, _ in found):
                found.append((*match.span(), key))
    return list(dict.fromkeys(key for _, _, key in sorted(found)))


def _find(text: str, names: Dict[str, str]) -> Optional[str]:
    """The key whose name occurs in the text as whole words. The longest name wins."""
    return max(find_all(text, names), key=lambda key: len(names[key]), default=None)


def negated(text: str) -> bool:
    return _NEGATED.search(text) is not None


def _find_device(text: str, vocabulary: Vocabulary) -> Optional[str]:
    names = {d: re.sub(r"\(.*?\)", "", n) for d, n in vocabulary.devices.items()}
    found = _find(text, names)
    if found is None and re.search(r"\b(?:this (?:device|computer|laptop|pc|phone)|here|inga)\b", text, re.I):
        return vocabulary.this_device or None
    return found


class IntentRouter:
    def __init__(self, classify: Optional[Callable[[str], Optional[str]]] = None):
        """`classify(text)` returns one task type name, or anything else if unsure. Only a label is ever used."""
        self.classify = classify

    @staticmethod
    def is_action(text: str) -> bool:
        """Whether the rules see a request in this, without asking a model."""
        return not HOW_TO.search(text) and any(pattern.search(text) for _, pattern in _RULES)

    @staticmethod
    def maybe_command(text: str) -> bool:
        return _MAYBE_COMMAND.search(text) is not None

    def recognize(self, text: str, vocabulary: Vocabulary, about: Optional[Intent] = None) -> Intent:
        """`about` is an earlier part of the same message: "... and fix it" means its project."""
        text = text.strip()
        if len(text) > MAX_COMMAND_CHARS or HOW_TO.search(text) or _NEGATED.search(text):
            return Intent(TaskType.CHAT, text, decided_by="rule")
        for task_type, pattern in _RULES:
            if pattern.search(text):
                return self._fill(task_type, text, vocabulary, "rule", about)
        if self.classify is not None and _MAYBE_COMMAND.search(text):
            try:
                label = TaskType(str(self.classify(text) or "").strip().lower())
            except Exception:  # noqa: BLE001 - no model, or not a label: treat it as conversation
                label = TaskType.CHAT
            intent = self._fill(label, text, vocabulary, "model")
            grounded = intent.question is None and (label not in NEEDS_PROJECT or _find(
                text, {p: p for p in vocabulary.projects}) is not None)
            if grounded:
                return intent
        return Intent(TaskType.CHAT, text, decided_by="default")

    def _fill(self, task_type: TaskType, text: str, vocabulary: Vocabulary, by: str,
              about: Optional[Intent] = None) -> Intent:
        intent = Intent(task_type, text, decided_by=by, device=_find_device(text, vocabulary))
        project = _find(text, {p: p for p in vocabulary.projects})
        if project is None and about is not None and about.project and not self._other_names(intent, vocabulary):
            project, intent.device = about.project, intent.device or about.device
        if task_type in (TaskType.RUN_APP, TaskType.OPEN_APP):
            # "start app-a" runs a project, "start firefox" opens an app
            intent.task_type = TaskType.RUN_APP if project else TaskType.OPEN_APP
            if project is None:
                match = _APP.search(text)
                name = next((g for g in match.groups() if g), "").lower() if match else ""
                if not name or name in GENERIC_WORDS:
                    intent.question, name = "Which app or project should I start?", ""
                intent.app = name or None
                return intent
        if intent.task_type in NEEDS_PROJECT:
            intent.project = project
            if project is None:
                self._ask_project(intent, vocabulary)
        elif task_type == TaskType.MEMORY_STORE:
            intent.content = _STORE_WORDS.sub("", text).strip()
            if not intent.content:
                intent.question = "What should I remember?"
        elif task_type == TaskType.MEMORY_QUERY:
            intent.content = _QUERY_WORDS.sub(" ", text).strip() or text
        return intent

    @staticmethod
    def _other_names(intent: Intent, vocabulary: Vocabulary) -> List[str]:
        """What the message names that is no known project."""
        device = _words(re.sub(r"\(.*?\)", "", vocabulary.devices.get(intent.device or "", "")))
        found = [m.group("n").rstrip(".") for m in _NAMED.finditer(intent.text)]
        found += [next(g for g in m.groups() if g) for m in _APP.finditer(intent.text)
                  if intent.task_type in (TaskType.RUN_APP, TaskType.OPEN_APP)]
        return [n for n in found if n.lower() not in GENERIC_WORDS and _words(n) not in device]

    @classmethod
    def _ask_project(cls, intent: Intent, vocabulary: Vocabulary) -> None:
        known = ", ".join(vocabulary.projects) or "none yet"
        named = cls._other_names(intent, vocabulary)
        if named:
            intent.question = f"I don't know a project called '{named[-1]}'. Known projects: {known}."
        elif len(vocabulary.projects) == 1:
            intent.project = vocabulary.projects[0]
        else:
            intent.question = f"Which project? Known projects: {known}."


CLASSIFY_PROMPT = (
    "Classify the message into exactly one label. Reply with the label only.\n"
    "status_check: asks how a device is doing\nopen_app: wants an application opened\n"
    "project_analysis: wants a code project described\nrun_tests: wants a project's tests run\n"
    "fix_errors: wants errors in a project fixed\nrun_app: wants a project started\n"
    "memory_store: tells you something to remember\nmemory_query: asks about something remembered\n"
    "chat: anything else, or unsure")
