"""Which known project does the owner mean? People say "the AI club project", not AI_CLUB_WEBSITE.

Only names that exist on a device, now or as remembered, can come out. With more than one fitting name the owner is
asked to choose, and a weak resemblance is asked about as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Set

SIMILAR = 0.8  # "timetabel" / "timetable"; "shop" / "stop" is 0.75
MIN_FUZZY = 4  # shorter words resemble too much


@dataclass
class Match:
    project: Optional[str] = None  # certain enough to use
    choices: List[str] = field(default_factory=list)  # the owner has to say which
    said: str = ""  # the words that were taken as a name


def tokens(name: str) -> List[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)  # ShopAdmin
    return [t for t in re.split(r"[\W_]+", spaced.lower()) if t]


def _fits(word: str, parts: List[str]) -> float:
    """How well a word names part of a project: 1 for the same, less for a misspelling, 0 for neither."""
    if word in parts:
        return 1.0
    if len(word) < MIN_FUZZY:
        return 0.0
    if any("".join(parts[i:]).startswith(word) for i in range(len(parts))):  # "aiclub", "sched"
        return 0.95
    best = max((SequenceMatcher(None, word, p).ratio() for p in parts if len(p) >= MIN_FUZZY), default=0.0)
    return best * 0.9 if best >= SIMILAR else 0.0


def match_partial(text: str, projects: Iterable[str], ignore: Set[str]) -> Match:
    """`ignore`: words that are part of the request and no name. They may only help to choose between names."""
    words = list(dict.fromkeys(tokens(text)))
    naming = [w for w in words if w not in ignore]
    scored = []
    for project in projects:
        parts = tokens(project)
        hits = {w: _fits(w, parts) for w in naming}
        if not any(hits.values()):
            continue
        extra = sum(0.5 for w in words if w in ignore and len(w) > 2 and w in parts)
        scored.append((sum(hits.values()) + extra, project, [w for w in naming if hits[w]], parts))
    if not scored:
        return Match()
    top = max(s[0] for s in scored)
    best = [s for s in scored if top - s[0] < 0.2]
    said = " ".join(best[0][2])
    if len(best) > 1:
        return Match(choices=sorted(s[1] for s in best), said=said)
    _, project, used, parts = best[0]
    # "school website" resembles AI_CLUB_WEBSITE in one word, but "school" speaks against it
    if len(used) < len(naming) and len(used) * 2 < len(parts):
        return Match(choices=[project], said=" ".join(naming))
    return Match(project, said=said)
