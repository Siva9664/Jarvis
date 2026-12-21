"""What does the owner want? Rules decide; a small model may only pick a label when the rules find nothing.

The result holds a task type and names that exist: a project or device the owner's devices really have, an app named
in the message. A model's answer is used only if it is one of the known labels and the names it needs are in the
message itself, so a model can never invent something to act on.

Understands English, some Tamil, and the Tanglish in `planning.tanglish`. The Tamil and Tanglish wording was written by a
developer and NEEDS REVIEW BY A NATIVE SPEAKER.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from planning import tanglish
from planning.names import Match, match_partial

# Commands are short. Longer text is probably pasted, and pasted text must not be able to start anything.
MAX_COMMAND_CHARS = 300


class TaskType(str, Enum):
    STATUS_CHECK = "status_check"
    APP_STATUS = "app_status"
    OPEN_APP = "open_app"
    PROJECT_ANALYSIS = "project_analysis"
    RUN_TESTS = "run_tests"
    FIX_ERRORS = "fix_errors"
    RUN_APP = "run_app"
    LINK_PROJECT = "link_project"
    MEMORY_STORE = "memory_store"
    MEMORY_QUERY = "memory_query"
    CHAT = "chat"


NEEDS_PROJECT = {TaskType.PROJECT_ANALYSIS, TaskType.RUN_TESTS, TaskType.FIX_ERRORS, TaskType.RUN_APP,
                 TaskType.APP_STATUS}
ACTIONS = set(TaskType) - {TaskType.CHAT}


@dataclass
class Vocabulary:
    """Names that exist right now."""
    projects: List[str] = field(default_factory=list)
    devices: Dict[str, str] = field(default_factory=dict)  # device id -> name
    this_device: str = ""
    systems: Dict[str, str] = field(default_factory=dict)  # device id -> operating system, "Ubuntu 24.04"
    links: Dict[str, Dict[str, str]] = field(default_factory=dict)  # project -> service -> device, as the owner said
    chosen: Optional[str] = None  # the owner's answer to "which project?" for this message, or known from the history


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
    choices: List[str] = field(default_factory=list)  # projects to choose from
    device_why: str = ""  # why it is this device, when the owner did not name it in this message
    named: bool = False  # the project was named in this text, not taken over from another part


HOW_TO = re.compile(r"^\s*(?:how|why|what(?:'s| is| are| does)? (?!.*\b(?:battery|status|remember)\b)|explain|teach|"
                     r"write|should|is it(?!\s+(?:still\s+|already\s+)?(?:running|up|alive|down)\b)|epdi|eppadi|yen|எப்படி|ஏன்)\b", re.I)
_NEGATED = re.compile(r"\b(?:don'?t|do not|never|stop|cancel)\b|வேண்டாம்|பண்ணாதே|செய்யாதே|" + tanglish.NEGATION, re.I)
_WAKE = re.compile(r"^\s*(?:(?P<sure>(?:hey|hi|hello|ok|okay|yo|dei|vanakkam)[\s,]+(?:jarvis|ஜார்விஸ்)\b|"
                   r"(?:jarvis|ஜார்விஸ்)\s*[,:;!.-]+(?=\s|$))|(?:jarvis|ஜார்விஸ்)\s+)[\s,:;!.-]*", re.I)
_WAKE_END = re.compile(r"\s*,\s*(?:hey\s+)?jarvis\s*[.!?]*$", re.I)
_GO = r"(?:" + tanglish.DO[3:-1] + r"|பண்ணு|பண்ணுங்க|செய்|போடு)"

# First match wins, so the more specific request comes first.
_RULES: List[Tuple[TaskType, "re.Pattern[str]"]] = [(t, re.compile(p, re.I)) for t, p in (
    (TaskType.MEMORY_QUERY, r"\b(?:what do you (?:remember|know) about|what did i (?:tell|say to) you|do you remember|"
                            r"recall|(?:nyabagam|gnabagam) (?:irukka|iruka))\b|ஞாபகம் இருக்கா|நினைவிருக்கா"),
    (TaskType.MEMORY_STORE, r"^\s*(?:please\s+)?(?:remember|note|keep in mind)\b|"
                            r"\b(?:nyabagam|gnabagam) (?:vechuko|vachuko|vaichuko|vechukko)\b|"
                            r"ஞாபகம் (?:வெச்சுக்கோ|வைத்துக்கொள்)|நினைவில் (?:வை|வைத்துக்கொள்)"),
    (TaskType.APP_STATUS, r"\b(?:is|are|it'?s|they'?re|if|whether)\b(?!.*\b(?:tests?|running (?:hot|out|low))\b).*"
                          r"\b(?:running|up|alive|started|stopped|down|listening)\b(?:\s+(?:on|at|in|from|now|yet|again|or|"
                          r"right|still|currently|and)\b.*)?\s*[?.!]*\s*$|^\s*(?!run\b|start\b|.*\btests?\b)[\w .-]+\s+running\s*(?:ah)?\s*\?*\s*$|"
                          r"ஓடுதா|ஓடுகிறதா|ஓடிட்டு இருக்கா|ஓடிக்கொண்டிருக்கிறதா"),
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
    (TaskType.RUN_TESTS, r"^\s*(?:please\s+)?check\b.*\bfor\s+(?:any\s+)?(?:errors?|bugs?|problems?|issues?)\b"),
    *((TaskType(name), pattern) for name, pattern in tanglish.PATTERNS),
)]
_CHECK = re.compile(tanglish.CHECK, re.I)  # what is checked decides: a project's tests or a device's status
# Worth asking a small model: the message could be a request, but no rule recognised it.
_MAYBE_COMMAND = re.compile(r"\b(?:run|start|open|launch|test|fix|check|build|remember|status|pannu|panu|podu|seyyi|"
                            r"sari|anuppu)\b|\b" + tanglish.DO + r"\b|பண்ணு|செய்|திற|ஓட்டு|சரி", re.I)
_APP = re.compile(r"(?P<d>[a-z][\w.+-]{1,39})\s+(?:(?:ah|va)\s+)?" + tanglish.OPEN + r"\b|"
                  r"\b(?:open|launch|start)\s+(?!" + tanglish.DO + r"\b)(?:the\s+|my\s+)?(?P<a>[a-z][\w.+-]{1,39})|"
                  r"(?P<b>[a-z][\w.+-]{1,39})\s+(?:app\s+)?(?:(?:ah?|ai)\s+)?(?:open\b|திற)|(?P<c>[a-z][\w.+-]{1,39})\S*\s+திற", re.I)
_NAMED = re.compile(r"\b(?:for|in|of|project|fix|test|analy[sz]e|run|start|review|summari[sz]e)\s+(?:the\s+|my\s+)?"
                    r"(?:project\s+)?(?P<n>[A-Za-z][\w.-]*)", re.I)
GENERIC_WORDS = {"test", "tests", "error", "errors", "bug", "bugs", "it", "them", "this", "that", "project", "app", "all",
               "failing", "failed", "build", "code", "on", "in", "for", "the", "my", "and", "please", "pannu", "here",
               "python", "unit", "crash", "everything", "now", "again", "application", "program", "server"}
# Words of a request that are no part of a name. They can still help to choose between names that fit otherwise.
_REQUEST_WORDS = GENERIC_WORDS | tanglish.FILLER | set(
    "run runs running start open launch execute fix debug repair resolve check analyze analyse summarize summarise review "
    "inspect describe look overview status battery make get see help can could would you your me i we to of at with from "
    "by a an any some its their is are was be there have has had what which where when issue issues problem problems fail "
    "fails failure failures warning warnings report result results show tell give backend frontend website site web "
    "service folder called named using use up out first then also vidu thappu python3 pytest if whether still currently right up down alive started stopped listening port home yet "
    "already api please pending remaining open left".split())
_PLAIN = re.compile("|".join((tanglish.DO, tanglish.SEE, tanglish.RUN, tanglish.OPEN)), re.I)
# Said in several words, or also likely to be part of a project's name.
_APP_NAMES = {"visual studio code": "code", "vs code": "code", "vscode": "code", "google chrome": "google-chrome"}
_COMMON_APPS = {"firefox", "chrome", "chromium", "vlc", "spotify", "terminal", "calculator", "settings", "code", "gimp",
                "telegram", "discord", "obs", "blender", "steam", "slack", "zoom"}
_STORE_WORDS = re.compile(r"^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+(?:that|this))?\s*[:,]?\s*|"
                          r"\s*\b(?:nyabagam|gnabagam) \w+\s*$|\s*ஞாபகம் \S+\s*$|\s*நினைவில் \S+\s*$", re.I)
_QUERY_WORDS = re.compile(r"\b(?:what do you (?:remember|know) about|what did i (?:tell|say to) you(?: about)?|"
                          r"do you remember|recall|(?:nyabagam|gnabagam) \w+)\b|ஞாபகம் இருக்கா|நினைவிருக்கா|[?]", re.I)


SERVICES = ("website", "server", "backend", "frontend", "api", "database", "bot", "service", "app")
_SERVICE = re.compile(r"\b(?:(website|web\s?site|site|web app)|(" + "|".join(SERVICES[1:]) + r"))\b", re.I)
# "my AI club website is (hosted) on my Ubuntu system"
_LINK = re.compile(
    r"^\s*(?:please\s+)?(?P<told>(?:remember|note)\s+(?:that\s+)?)?(?:(?:my|the|our)\s+)?(?P<what>(?!(?:what|which|who|where|"
    r"is|are|it|this|that|there)\b)\S.*?)\s+(?:(?:is|are)\s+(?:now\s+)?(?:(?:hosted|installed|deployed|located|kept|stored|"
    r"(?P<runs>running))\s+)?|(?:runs|lives)\s+)(?:on|in|at)\s+(?P<where>[^?]+?)\s*[.!]*\s*$", re.I)


def service(text: str) -> str:
    """The part of a project a text speaks of, or "" for all of it."""
    found = _SERVICE.search(text)
    word = "" if not found else "website" if found.group(1) else found.group(2).lower()
    return "" if word == "app" else word  # "the app" is all of it


def linked_device(links: Dict[str, Dict[str, str]], project: Optional[str], text: str) -> Optional[str]:
    """The device the owner linked to this project, or to the part of it that the text names."""
    known = links.get(project or "") or {}
    if service(text) in known:
        return known[service(text)]
    return next(iter(known.values())) if len(set(known.values())) == 1 else known.get("")


def _words(name: str) -> str:
    return re.sub(r"[\s_.-]+", " ", name).strip().lower()


def name_pattern(name: str) -> "re.Pattern[str]":
    """The name as whole words, however its words are joined: app-a, app_a, "App A"."""
    return re.compile(r"(?<![\w])" + r"[\s_.-]+".join(map(re.escape, _words(name).split()))
                      + (tanglish.SUFFIX if len(name) >= 4 else "") + r"(?![\w])", re.I)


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


_YES = re.compile(r"^\s*(?:yes|yeah|yep|yup|sure|correct|right|ok|okay|aa?maa?|ஆமா|ஆமாம்)\b", re.I)


def choose(text: str, choices: List[str]) -> Optional[str]:
    """Which of these the owner's short answer means, if it is clear."""
    if HOW_TO.search(text) or negated(text) or re.search(r"\b(?:not|no|illa|illai)\b", text, re.I) \
            or len(text.split()) > 6:
        return None
    found = find_all(text, {c: c for c in choices})
    if found:
        return found[0] if len(found) == 1 else None
    match = match_partial(text, choices, _REQUEST_WORDS - {"server", "backend", "frontend", "website", "site", "web", "app"})
    likely = [match.project] if match.project else match.choices
    if not likely and len(choices) == 1 and _YES.search(text):
        return choices[0]
    return likely[0] if len(likely) == 1 else None


def _known_app(text: str) -> str:
    for said, command in _APP_NAMES.items():
        if name_pattern(said).search(text):
            return command
    return next((w for w in re.findall(r"[a-z]+", text.lower()) if w in _COMMON_APPS), "")


def negated(text: str) -> bool:
    return _NEGATED.search(text) is not None


def _by_system(text: str, vocabulary: Vocabulary) -> List[str]:
    """Every device with the operating system the text speaks of: "my Ubuntu system"."""
    return [d for d, system in vocabulary.systems.items() for word in _words(system).split()[:1]
            if re.search(rf"\b{re.escape(word)}\s+(?:system|machine|computer|pc|laptop|box|server|device)\b", text, re.I)]


def _find_device(text: str, vocabulary: Vocabulary) -> Optional[str]:
    names = {d: re.sub(r"\(.*?\)", "", n) for d, n in vocabulary.devices.items()}
    found = _find(text, names)
    if found is None and re.search(r"\b(?:this (?:device|computer|laptop|pc|phone)|here|inga)\b", text, re.I):
        return vocabulary.this_device or None
    if found is None:  # "on the laptop" for a device called priya-laptop, if only one fits
        for word in re.findall(r"\b(?:on|in|of|from|at)\s+(?:the\s+|my\s+)?([\w-]+)|([\w-]+)\s*(?:la|oda)\b", text, re.I):
            fits = [d for d, n in names.items() if set(_words("".join(word)).split()) & set(_words(n).split())]
            if len(fits) == 1:
                return fits[0]
    if found is None:  # "my Ubuntu system"
        fits = _by_system(text, vocabulary)
        if len(fits) == 1:
            return fits[0]
    return found


def strip_wake(text: str, projects: Optional[List[str]] = None) -> str:
    """The message without "hey jarvis" or "jarvis," around it. Empty when nothing else was said."""
    while True:
        match = _WAKE.match(text)
        # "jarvis tests run pannu" may be about a project of that name
        if match and not match.group("sure") and any(_words(p) == "jarvis" for p in projects or []):
            match = None
        if not match:
            break
        text = text[match.end():]
    return _WAKE_END.sub("", text).strip()


class IntentRouter:
    def __init__(self, classify: Optional[Callable[[str], Optional[str]]] = None):
        """`classify(text)` returns one task type name, or anything else if unsure. Only a label is ever used."""
        self.classify = classify

    @staticmethod
    def is_action(text: str) -> bool:
        """Whether the rules see a request in this, without asking a model."""
        return not HOW_TO.search(text) and (
            any(pattern.search(text) for _, pattern in _RULES) or _CHECK.search(text) is not None)

    @staticmethod
    def maybe_command(text: str) -> bool:
        return _MAYBE_COMMAND.search(text) is not None

    def recognize(self, text: str, vocabulary: Vocabulary, about: Optional[Intent] = None) -> Intent:
        """`about` is an earlier part of the same message: "... and fix it" means its project."""
        text = strip_wake(text, vocabulary.projects) or text.strip()
        if len(text) > MAX_COMMAND_CHARS or HOW_TO.search(text) or _NEGATED.search(text):
            return Intent(TaskType.CHAT, text, decided_by="rule")
        link = self._link(text, vocabulary)
        if link is not None:
            return link
        if _SERVICE.search(text) and not re.search(r"\b(?:tests?|errors?|bugs?)\b", text, re.I) and (
                re.match(r"\s*(?:please\s+)?check\b", text, re.I) or _CHECK.search(text)):
            project = self._project(TaskType.APP_STATUS, text, vocabulary).project
            if project in vocabulary.links:  # "check my AI club server": what the owner said runs somewhere
                return self._fill(TaskType.APP_STATUS, text, vocabulary, "rule", about)
        for task_type, pattern in _RULES:
            if pattern.search(text):
                return self._fill(task_type, text, vocabulary, "rule", about)
        if _CHECK.search(text):
            device = _find_device(text, vocabulary)
            intent = self._fill(TaskType.RUN_TESTS, text, vocabulary, "rule", about)
            if not intent.named and device:
                return Intent(TaskType.STATUS_CHECK, text, device=device)
            if intent.named or intent.choices or about is not None:
                return intent
        if self.classify is not None and _MAYBE_COMMAND.search(text):
            try:
                label = TaskType(str(self.classify(text) or "").strip().lower())
            except Exception:  # noqa: BLE001 - no model, or not a label: treat it as conversation
                label = TaskType.CHAT
            if label == TaskType.LINK_PROJECT:  # only the rules can tell which project and device
                label = TaskType.CHAT
            intent = self._fill(label, text, vocabulary, "model")
            grounded = intent.question is None and (label not in NEEDS_PROJECT or intent.named)
            if grounded:
                return intent
        return Intent(TaskType.CHAT, text, decided_by="default")

    def _link(self, text: str, vocabulary: Vocabulary) -> Optional[Intent]:
        """Where the owner says a project is. Anything that is not about a known device is ordinary talk."""
        said = _LINK.match(text)
        if not said or (said.group("runs") and not said.group("told")):  # "app-a is running on the laptop" may be a question
            return None
        where = f"on {said.group('where')}"
        device = _find_device(where, vocabulary)
        several = _by_system(where, vocabulary) if device is None else []
        if device is None and not several:
            return None
        intent = Intent(TaskType.LINK_PROJECT, text, device=device, content=service(said.group("what")))
        match = self._project(TaskType.APP_STATUS, said.group("what"), vocabulary)
        intent.project = match.project or vocabulary.chosen
        if intent.project is None and match.choices:
            return self._ask_which(intent, match, vocabulary)
        if intent.project is None:
            return None
        intent.named = match.project is not None
        if several:  # to save it as an ordinary note would look as if the link was made
            names = sorted(vocabulary.devices.get(d, d) for d in several)
            intent.question = (f"{', '.join(names[:-1])} and {names[-1]} both fit that. " if len(names) == 2 else
                               f"{', '.join(names[:-1])} and {names[-1]} all fit that. ") + \
                f"Please say it again with the name of the device, for example: “{intent.project} is on {names[0]}”."
        return intent

    def _fill(self, task_type: TaskType, text: str, vocabulary: Vocabulary, by: str,
              about: Optional[Intent] = None) -> Intent:
        intent = Intent(task_type, text, decided_by=by, device=_find_device(text, vocabulary))
        match = self._project(task_type, text, vocabulary)
        project, intent.named = match.project, match.project is not None
        if project is None and match.choices and vocabulary.chosen is None:
            return self._ask_which(intent, match, vocabulary)
        if project is None and vocabulary.chosen and (task_type in NEEDS_PROJECT or match.choices):
            project = vocabulary.chosen  # the owner's answer to our question about this very message
        if project is None and about is not None and about.choices and not self._other_names(intent, vocabulary):
            intent.question, intent.choices = about.question, about.choices  # the same project, still to be chosen
            return intent
        if project is None and about is not None and about.project and not self._other_names(intent, vocabulary):
            project, intent.device = about.project, intent.device or about.device
        if task_type == TaskType.APP_STATUS and project is None and intent.device \
                and not self._other_names(intent, vocabulary):
            return Intent(TaskType.STATUS_CHECK, text, device=intent.device, decided_by=by)  # "is my laptop running?"
        if task_type in (TaskType.RUN_APP, TaskType.OPEN_APP):
            # "start app-a" runs a project, "start firefox" opens an app
            intent.task_type = TaskType.RUN_APP if project else TaskType.OPEN_APP
            if project is None:
                found = _APP.search(text)
                name = _known_app(text) or (next((g for g in found.groups() if g), "").lower() if found else "")
                if not name or (name in GENERIC_WORDS | tanglish.FILLER and not _known_app(text)):
                    if len(vocabulary.projects) == 1 and not self._other_names(intent, vocabulary):
                        intent.task_type, intent.project = TaskType.RUN_APP, vocabulary.projects[0]
                        return intent
                    if vocabulary.projects:
                        intent.choices = list(vocabulary.projects)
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
    def _project(task_type: TaskType, text: str, vocabulary: Vocabulary) -> Match:
        """The project named in the text: in full, or recognisably. Several that fit equally become a question."""
        if task_type not in NEEDS_PROJECT | {TaskType.OPEN_APP}:
            return Match()
        found = find_all(text, {p: p for p in vocabulary.projects})
        if not found and not (task_type in (TaskType.RUN_APP, TaskType.OPEN_APP) and _known_app(text)):
            devices = {w for n in vocabulary.devices.values() for w in _words(re.sub(r"\W", " ", n)).split()}
            plain = {w for w in re.findall(r"\w+", text.lower()) if _PLAIN.fullmatch(w)}
            match = match_partial(text, vocabulary.projects, _REQUEST_WORDS | devices | plain)
        else:
            match = Match(found[0]) if len(found) == 1 else Match(choices=found, said=" ".join(found))
        if vocabulary.chosen in match.choices:
            return Match(vocabulary.chosen, said=match.said)
        return match

    @staticmethod
    def _ask_which(intent: Intent, match: Match, vocabulary: Vocabulary) -> Intent:
        intent.choices = match.choices
        if len(match.choices) == 1:
            others = ", ".join(p for p in vocabulary.projects if p not in match.choices)
            intent.question = f"I don't know a project called '{match.said}'. Do you mean {match.choices[0]}?" \
                + (f" I also know {others}." if others else "")
        else:
            listed = ", ".join(match.choices[:-1]) + f" or {match.choices[-1]}"
            intent.question = f"Which project do you mean: {listed}?"
        return intent

    @staticmethod
    def _other_names(intent: Intent, vocabulary: Vocabulary) -> List[str]:
        """What the message names that is no known project."""
        device = _words(re.sub(r"\(.*?\)", "", vocabulary.devices.get(intent.device or "", "")))
        found = [m.group("n").rstrip(".") for m in _NAMED.finditer(intent.text)]
        found += [next(g for g in m.groups() if g) for m in _APP.finditer(intent.text)
                  if intent.task_type in (TaskType.RUN_APP, TaskType.OPEN_APP)]
        if _PLAIN.search(intent.text) or intent.task_type == TaskType.APP_STATUS:  # Tamil word order: the name comes before the request
            found += [w.rstrip(".") for w in re.findall(r"[A-Za-z][\w.-]*", re.sub(r"'\w+", "", intent.text))]
        return [n for n in found if tanglish.ENDING.sub("", n.lower()) not in _REQUEST_WORDS and n.lower() not in _REQUEST_WORDS and not _PLAIN.fullmatch(n)
                and _words(n) not in device]

    @classmethod
    def _ask_project(cls, intent: Intent, vocabulary: Vocabulary) -> None:
        known = ", ".join(vocabulary.projects) or "none yet"
        named = cls._other_names(intent, vocabulary)
        if named:
            said = " ".join(dict.fromkeys(named)) if intent.task_type == TaskType.APP_STATUS else named[-1]
            intent.question = f"I don't know a project called '{said}'. Known projects: {known}."
            intent.choices = list(vocabulary.projects)
        elif len(vocabulary.projects) == 1:
            intent.project = vocabulary.projects[0]
        else:
            intent.question = f"Which project? Known projects: {known}."
            intent.choices = list(vocabulary.projects)


CLASSIFY_LIMITS = {"think": False, "temperature": 0, "num_predict": 12, "num_ctx": 1024}


def read_label(answer: str) -> Optional[str]:
    words = answer.split()
    return words[0].strip(".:\"'`*") if words else None


def in_tamil(text: str) -> bool:
    """Tamil, in its own letters or in Latin ones. A model must have shown that it understands that."""
    return re.search("[\u0b80-\u0bff]", text) is not None or _TANGLISH.search(text) is not None


_TANGLISH = re.compile(rf"\b(?:{'|'.join((tanglish.DO, tanglish.SEE, tanglish.RUN, tanglish.OPEN))})\b|\b(?:"
                       + "|".join(sorted(tanglish.FILLER - {"la", "le", "da", "bro", "um", "va", "machi", "en", "ah", "di"}))
                       + r")\b|" + tanglish.NEGATION, re.I)


CLASSIFY_PROMPT = (
    "Classify the message into exactly one label. Reply with the label only.\n"
    "status_check: asks how a device is doing\napp_status: asks whether a project's app is running\nopen_app: wants an application opened\n"
    "project_analysis: wants a code project described\nrun_tests: wants a project's tests run\n"
    "fix_errors: wants errors in a project fixed\nrun_app: wants a project started\n"
    "memory_store: tells you something to remember\nmemory_query: asks about something remembered\n"
    "chat: anything else, or unsure")
