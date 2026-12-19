"""Tanglish (Tamil in Latin letters) wording for the main kinds of request.

    !! NEEDS NATIVE-SPEAKER REVIEW !!
    Written by a developer. No native speaker has checked these words, spellings or examples yet. The list for the
    reviewer, with every example and what JARVIS understands, is docs/tanglish-review.md. Set REVIEWED to the
    reviewer's name and the date only after a person has really done it.

Spelling is not fixed in Tanglish, so common variants are listed. Tamil script is handled in `planning.intents`.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

REVIEWED: Optional[str] = None

# "do": the verb that turns an English word into a request ("run pannu")
DO = (r"(?:pann?u(?:nga|ngo|da)?|pann?idu(?:nga)?|pann?ividu|pann?anum|pann?alaam|pann?alam|pann?i(?:tu|ttu)?|"
      r"podu(?:nga)?|poda|sei|seyyi|seiyu|seinga|senju|kudu(?:nga)?)")
SEE = r"(?:paa?ru(?:nga)?|paa?thu|paa?ththu)"
RUN = r"(?:oo?ttu(?:nga)?|oo?davidu|oda\s*vidu)"
OPEN = r"(?:th?ora(?:nga)?|thira(?:nga)?|thirandhu|thoranthu)"

# In the order in which they are tried.
PATTERNS: List[Tuple[str, str]] = [
    ("app_status", r"\b(?:ooduth?aa?|oduth?aa?|odudh?aa?|oodudh?aa?|odu[dt]h?u ?(?:ah?|la)|odi(?:kit+u|t+u|kondu)\s+iru(?:k)?ka|"
                   r"run(?:ning)?\s+(?:aa?gu[dt]h?aa?|aa?yi(?:t+u|du?chu?)\s*(?:ah?|iru(?:k)?ka)|iru(?:k)?ka|la\s+iru(?:k)?ka|ah))\b"),
    ("fix_errors", rf"\b(?:fix|debug|repair|sari|seri|sariya)\s+{DO}\b|\b(?:sari|seri)\s*(?:aakku|akku|aaku)\b|"
                   rf"\b(?:errors?|bugs?|thappu|prachana[iy]?|problems?)\b.*\b(?:sari|seri)\b"),
    ("run_tests", rf"\btests?\b.*\b(?:{DO}|{RUN}|{SEE})\b|"
                  rf"\b(?:errors?|bugs?|thappu|problems?|prachana[iy]?)\b.*\b(?:check\s+{DO}|{SEE}|iru(?:k)?ka)\b"),
    ("status_check", rf"\b(?:battery|status|charge|memory|temperature)\b.*\b(?:evlo|evalo|evvalavu|enna|{SEE}|check|"
                     rf"iru(?:k)?ku|sollu)\b|\b(?:epdi|eppadi|yepdi)\s+iru(?:k)?ku\b|"
                     rf"\bonline\s*(?:la)?\s*(?:ah\s+)?iru(?:k)?ka\b"),
    ("run_app", rf"\b(?:run|start|launch)\s+{DO}\b|\b{RUN}\b|\bstart\s+aa?kk?u\b"),
    ("open_app", rf"\b(?:open)\s+{DO}\b|\b{OPEN}\b"),
]
# "<project> check pannu": its tests. "<device> check pannu": how the device is doing.
CHECK = rf"\bcheck\s+{DO}\b|\b{SEE}\b"

NEGATION = (r"\b(?:vend[ae]m|venda|vendaam|venaam?|venam|pann?ath[ae](?:nga)?|pann?adh[ae](?:nga)?|pann?aadh?[ae]|"
            r"nirutt?hu|niruthu)\b")
# Words that carry no name: endings written apart, "my", "this", "which is", "please" ...
FILLER = set("la le ah oda va ku kku um en ennoda enoda yen indha intha andha antha irukura irukra irukkura irukka iruka "
             "iruku irukku konjam koncham da dei di bro anna thambi machi ippo ippa ipo seekiram udane mattum ellam "
             "ellaam oru kooda apram appuram sollu enna evlo epdi eppadi sari seri".split())
# Endings written onto a name: "shopla", "laptopoda"
SUFFIX = r"(?:la|oda|kku|ku|ah)?"

ENDING = re.compile(r"(?:la|oda|kku|ku)$")

# What each example means: (said, task type, project or app or device). Used by the tests and the review list.
# Known projects: app-a, AI_CLUB_WEBSITE, timetable-scheduler. Known devices: phone, laptop, GPU-PC.
EXAMPLES: List[Tuple[str, str, str]] = [
    ("app-a run pannu", "run_app", "app-a"),
    ("app-a va start pannunga", "run_app", "app-a"),
    ("timetable scheduler ottu", "run_app", "timetable-scheduler"),
    ("app-a start panni vidu", "run_app", "app-a"),
    ("firefox open pannu", "open_app", "firefox"),
    ("laptop la firefox open pannunga", "open_app", "firefox"),
    ("firefox thora", "open_app", "firefox"),
    ("laptop check pannu", "status_check", "laptop"),
    ("laptop battery evlo iruku", "status_check", "laptop"),
    ("laptop epdi iruku", "status_check", "laptop"),
    ("app-a oduthaa", "app_status", "app-a"),
    ("timetable scheduler running ah", "app_status", "timetable-scheduler"),
    ("laptop la app-a run aagutha", "app_status", "app-a"),
    ("ai club website odikittu iruka", "app_status", "AI_CLUB_WEBSITE"),
    ("app-a check pannu", "run_tests", "app-a"),
    ("app-a la error iruka paaru", "run_tests", "app-a"),
    ("ai club la errors check pannunga", "run_tests", "AI_CLUB_WEBSITE"),
    ("app-a test pannu", "run_tests", "app-a"),
    ("app-a oda tests run pannu", "run_tests", "app-a"),
    ("timetable tests ottu", "run_tests", "timetable-scheduler"),
    ("app-a fix pannu", "fix_errors", "app-a"),
    ("app-a la irukura errors fix pannunga", "fix_errors", "app-a"),
    ("ai club error sari pannu", "fix_errors", "AI_CLUB_WEBSITE"),
    ("app-a va seri pannidu", "fix_errors", "app-a"),
]
NOT_REQUESTS: Dict[str, str] = {
    "app-a run panna vendam": "a refusal",
    "tests run pannadha": "a refusal",
    "epdi tests run pannanum": "a question",
}
