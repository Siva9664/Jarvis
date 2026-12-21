"""One message can ask for several things. Every part gets its own place in the result; none can disappear.

`understand` cuts the message at words such as "and", "then" or "apram" and gives every piece to the intent rules.
A piece ends up as exactly one of these:

    an intent          carried out, in the order it was said
    unsupported        something we cannot do: the reply quotes it
    joined             only a detail ("..., on the laptop"), so it belongs to the piece before it

When it is unclear what the owner meant, nothing is planned and `question` says what to clear up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

from planning import tanglish
from planning.intents import (
    ACTIONS,
    GENERIC_WORDS,
    HOW_TO,
    MAX_COMMAND_CHARS,
    NEEDS_PROJECT,
    Intent,
    IntentRouter,
    TaskType,
    Vocabulary,
    find_all,
    name_pattern,
    negated,
    strip_wake,
)

MAX_PARTS = 6

_CUT = re.compile(
    r"\s*(?:[.!?;]+(?=\s|$)|\n|,|&)\s*(?:(?:and|then|also)\b\s*)*|"
    r"\s+(?:and|then|also|plus|after that|afterwards|as well as|matrum|apram|appuram|aprom|appram|apparam|piragu|"
    r"piragu|மற்றும்|அப்புறம்|பிறகு)(?:\s+(?:then|also|after that))*\s+|"
    # "... panni" = "having done ...": the next request follows without any other word
    r"(?<=\bpanni)\s+|(?<=\bpannitu)\s+|(?<=\bpannittu)\s+|(?<=பண்ணி)\s+|(?<=பண்ணிட்டு)\s+", re.I)
_LEAD = re.compile(r"^(?:(?:and|then|also|now|apram|appuram|piragu|அப்புறம்|பிறகு)\s+)+", re.I)
# "... and report the errors": the reply always says how it went
_REPORT = re.compile(r"^(?:please\s+)?(?:(?:prepare|make|create|give me|send me)\s+(?:a|the)\s+(?:short\s+)?(?:report|summary)$|"
                     r"(?:report|show|tell|give|send)\b(?:\s+(?:back|to|me|us|the|all|any|about|its|their|"
                     r"how|it|went|errors?|results?|outcome|output|failures?|status))*$)", re.I)
_DETAIL_WORDS = (GENERIC_WORDS - {"build", "test"}) | tanglish.FILLER | {"vidu"} | set(
    "a an any its their on in at of to with from using by via please thanks thank you ok okay da bro sir quickly "
    "first warnings warning failures failure issues issue problems problem device machine computer laptop pc phone "
    "both immediately later today".split())

# A verb that the understood request does not explain may be a second request without a joining word.
_VERBS = {
    "fix": "fix repair debug resolve", "run": "run start launch execute open", "look": "analyze analyse summarize review "
    "inspect", "other": "deploy install uninstall delete remove email push merge commit restart reboot shutdown download "
    "upload rename copy move share publish release"}
_EXPLAINS = {
    TaskType.FIX_ERRORS: {"fix"}, TaskType.RUN_TESTS: {"run"}, TaskType.RUN_APP: {"run"}, TaskType.APP_STATUS: {"run"},
    TaskType.OPEN_APP: {"run"},
    TaskType.PROJECT_ANALYSIS: {"look"}, TaskType.STATUS_CHECK: set()}


@dataclass
class Part:
    text: str
    intent: Optional[Intent] = None  # None: not something we can do
    unclear: str = ""  # a word in it that may have been a further request


@dataclass
class Request:
    text: str
    parts: List[Part] = field(default_factory=list)
    question: Optional[str] = None
    choices: List[str] = field(default_factory=list)  # projects that would answer the question
    ignored_command: bool = False  # answered as chat although it contains something that looks like a command


def split(text: str, vocabulary: Vocabulary) -> List[str]:
    """Pieces in order. Names of projects and devices are never cut."""
    names = list(vocabulary.projects) + [re.sub(r"\(.*?\)", "", n) for n in vocabulary.devices.values()]
    keep = [m.span() for n in names if n.strip() for m in name_pattern(n).finditer(text)]
    pieces, start = [], 0
    for cut in _CUT.finditer(text):
        if cut.start() == cut.end() or any(a < cut.end() and cut.start() < b for a, b in keep):
            continue
        pieces.append(text[start:cut.start()])
        start = cut.end()
    pieces.append(text[start:])
    return [p for p in (_LEAD.sub("", p.strip()).strip() for p in pieces) if re.search(r"\w", p)]


def _names(text: str, vocabulary: Vocabulary) -> Tuple[List[str], List[str]]:
    projects = find_all(text, {p: p for p in vocabulary.projects})
    if not projects:  # "... of club and scheduler"
        match = IntentRouter._project(TaskType.RUN_TESTS, text, vocabulary)
        rest = re.sub(r"[\W_]+", " ", text.lower()).split()
        projects = [match.project] if match.project and all(
            w in match.said.split() or w in _DETAIL_WORDS for w in rest) else []
    return (projects,
            find_all(text, {d: re.sub(r"\(.*?\)", "", n) for d, n in vocabulary.devices.items()}))


def _only_details(text: str, vocabulary: Vocabulary) -> bool:
    if _REPORT.match(text.strip(" .!?")):
        return True
    for name in list(vocabulary.projects) + [re.sub(r"\(.*?\)", "", n) for n in vocabulary.devices.values()]:
        if name.strip():
            text = name_pattern(name).sub(" ", text)
    return all(w.lower() in _DETAIL_WORDS for w in re.findall(r"[^\W_]+(?:'\w+)?", text))


def _second_verb(part: Part, vocabulary: Vocabulary) -> str:
    if part.intent is None or part.intent.task_type not in _EXPLAINS:
        return ""
    text = part.text
    for name in [*vocabulary.projects, part.intent.app or ""]:
        if name:
            text = name_pattern(name).sub(" ", text)
    for group, words in _VERBS.items():
        if group not in _EXPLAINS[part.intent.task_type]:
            found = re.search(rf"\b(?:{'|'.join(words.split())})\b", text, re.I)
            if found:
                return found.group(0)
    return ""


def understand(router: IntentRouter, text: str, vocabulary: Vocabulary) -> Request:
    text = strip_wake(text, vocabulary.projects) or text.strip()
    request = Request(text)
    pieces = split(text, vocabulary)

    def whole() -> Request:
        intent = router.recognize(text, vocabulary)
        request.parts, request.question, request.choices = [Part(text, intent)], intent.question, intent.choices
        if intent.task_type == TaskType.CHAT:
            request.ignored_command = any(router.is_action(p) for p in pieces) if HOW_TO.search(text) \
                else router.maybe_command(text) or router.is_action(text)
        else:
            request.parts[0].unclear = _second_verb(request.parts[0], vocabulary)
        return request

    # Long text is probably pasted, and "how do I ... and ..." is one question.
    if len(pieces) < 2 or len(text) > MAX_COMMAND_CHARS or HOW_TO.search(text):
        return whole()
    actions = [router.is_action(p) for p in pieces]
    if not any(actions):
        return whole()  # ordinary conversation, or one request the rules only see as a whole
    conditional = next((p for p in pieces if re.match(r"(?:if|when|unless|otherwise|else)\b", p, re.I)), None)
    if conditional:  # carrying out "if not, start it" without looking at the condition could do damage
        request.question = (f"I can't follow conditions yet (“{conditional}”). Please ask the question first, and then "
                            "tell me what to do.")
        return request
    refused = next((p for p in pieces if negated(p)), None)
    if refused:  # does "don't" also cover what follows? A wrong guess would do something unwanted
        request.question = (f"You also told me not to do something (“{refused}”), and I am not sure what that covers. "
                            "Please send only what I should do.")
        return request

    parts: List[Part] = []
    for number, piece in enumerate(pieces):
        before = next((p.intent or _topic(p.text, vocabulary) for p in reversed(parts)
                       if p.intent is not None or _topic(p.text, vocabulary)), None)
        last = parts[-1] if parts else None
        if last and last.intent and last.intent.task_type == TaskType.MEMORY_STORE:
            if router.is_action(piece):
                request.question = (f"Should I only remember all of “{text}”, or also do “{piece}”? "
                                    "Please send the two separately.")
                return request
            _join(router, last, piece, text, vocabulary)
            continue
        if last and (_only_details(piece, vocabulary) or (not actions[number] and _names(piece, vocabulary)[0])):
            copies = _for_each_name(last, piece, vocabulary)
            if copies:
                parts += copies
            else:
                _join(router, last, piece, text, vocabulary)
            continue
        intent = router.recognize(piece, vocabulary, about=before)
        if last and last.intent and intent.project and not intent.named and intent.question is None and (
                intent.task_type, intent.project, intent.device) == (
                last.intent.task_type, last.intent.project, last.intent.device):
            last.text = _between(text, last.text, piece)  # "open shop and run the backend" is one thing said twice
            continue
        parts.append(Part(piece, intent if intent.task_type in ACTIONS else None))
        if number == 0 and parts[0].intent is None and _only_details(piece, vocabulary):
            parts.pop()  # "ok, run the tests" / "app-a: ..." has no request of its own
            pieces[1] = f"{piece} {pieces[1]}" if any(_names(piece, vocabulary)) else pieces[1]

    for i, part in enumerate(parts):  # "fix them and run the tests of app-a": the name comes later
        if part.intent and part.intent.question and part.intent.task_type in NEEDS_PROJECT | {TaskType.OPEN_APP}:
            later = next((p.intent for p in parts[i + 1:] if p.intent and p.intent.project), None)
            if later:
                part.intent = router.recognize(part.text, vocabulary, about=replace(later, device=None))
    if len(parts) > MAX_PARTS:
        request.question = f"That is {len(parts)} requests at once. Please send at most {MAX_PARTS}."
        return request
    for part in parts:
        part.unclear = _second_verb(part, vocabulary)
    request.parts = parts
    request.question = " ".join(dict.fromkeys(p.intent.question for p in parts if p.intent and p.intent.question)) or None
    asked = {tuple(p.intent.choices) for p in parts if p.intent and p.intent.question}
    request.choices = list(asked.pop()) if len(asked) == 1 else []  # one answer must settle all of it
    return request


def _between(text: str, first: str, last: str) -> str:
    """The stretch of the message from one piece to the other, with the words that joined them."""
    start = text.find(first)
    end = text.find(last, start + len(first))
    return text[start:end + len(last)] if start >= 0 and end >= 0 else f"{first} {last}"


def _topic(text: str, vocabulary: Vocabulary) -> Optional[Intent]:
    """The project an unsupported part is about: "build app-a and start it"."""
    projects = _names(text, vocabulary)[0]
    return Intent(TaskType.CHAT, text, project=projects[0]) if projects else None


def _join(router: IntentRouter, part: Part, piece: str, text: str, vocabulary: Vocabulary) -> None:
    joined = _between(text, part.text, piece)
    if part.intent is not None and not _REPORT.match(piece):
        again = router.recognize(joined, vocabulary)
        if again.task_type != part.intent.task_type:  # the detail must not turn it into something else
            return setattr(part, "text", joined)
        if again.project is None:
            again = replace(again, project=part.intent.project, question=part.intent.question)
        part.intent = again
    part.text = joined


def _for_each_name(last: Part, piece: str, vocabulary: Vocabulary) -> List[Part]:
    """ "run the tests of app-a and shop": the same request for the other names."""
    if last.intent is None:
        return []
    projects, devices = _names(piece, vocabulary)
    if last.intent.task_type in NEEDS_PROJECT and last.intent.project:
        return [Part(piece, replace(last.intent, project=p, text=piece, device=(devices or [last.intent.device])[0]))
                for p in projects if p != last.intent.project]
    if last.intent.task_type == TaskType.STATUS_CHECK and last.intent.device:
        return [Part(piece, replace(last.intent, device=d, text=piece)) for d in devices if d != last.intent.device]
    return []
