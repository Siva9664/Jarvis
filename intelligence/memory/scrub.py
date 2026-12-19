"""Credential and personal-data scrubbing.

`scrub_secrets` runs before anything is persisted to memory or synced.
`scrub_pii` additionally runs before text becomes training data.
"""

from __future__ import annotations

import re
from typing import List, Tuple

REDACTED = "[REDACTED_CREDENTIAL]"

_SECRET_PATTERNS: List[re.Pattern] = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[^\n]*"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),  # JWT
    re.compile(r"(?i)\b(?:bearer)\s+[A-Za-z0-9_\-\.=]{16,}"),
    # key: value / key=value where the key names a secret; value up to whitespace.
    re.compile(
        r"(?i)\b(api[_-]?key|secret|token|passw(?:or)?d|passphrase|pwd|auth[_-]?token|private[_-]?key)"
        r"(\s*[:=]\s*|\s+is\s+)(['\"]?)[^\s'\"]{4,}\3"
    ),
]

_PII_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"), "[PHONE]"),  # Indian mobile
    (re.compile(r"(?<!\d)\+?\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}(?!\d)"), "[PHONE]"),
    (re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "[ID_NUMBER]"),  # Aadhaar-like
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[ID_NUMBER]"),  # PAN
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
]


def _redact_secret(match: re.Match) -> str:
    if match.lastindex and match.lastindex >= 2 and match.group(1):
        return f"{match.group(1)}{match.group(2)}{REDACTED}"
    return REDACTED


def scrub_secrets(text: str) -> str:
    for pat in _SECRET_PATTERNS:
        text = pat.sub(_redact_secret, text)
    return text


def contains_secret(text: str) -> bool:
    return scrub_secrets(text) != text


def scrub_pii(text: str) -> str:
    text = scrub_secrets(text)
    for pat, repl in _PII_PATTERNS:
        text = pat.sub(repl, text)
    return text
