"""Layer 9: PII / secret detection and redaction (regex-based, deterministic).

Covers structured identifiers. Free-text names need NER (e.g. Microsoft Presidio); the
`Redactor` interface lets that drop in later without touching callers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


@dataclass(frozen=True)
class _Rule:
    label: str
    pattern: re.Pattern[str]
    validator: object = None  # callable(str) -> bool


_RULES: list[_Rule] = [
    _Rule("SECRET", re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}\b")),
    _Rule("SECRET", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}", re.IGNORECASE)),
    _Rule("SECRET", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    _Rule("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    _Rule(
        "CARD",
        re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        lambda s: _luhn_ok(re.sub(r"\D", "", s)) and 13 <= len(re.sub(r"\D", "", s)) <= 19,
    ),
    _Rule("PHONE", re.compile(r"(?<![\w])(?:\+?61[ -]?|0)[2-478](?:[ -]?\d){8}\b")),
    _Rule("TFN", re.compile(r"\b\d{3}[ -]?\d{3}[ -]?\d{3}\b")),
    _Rule("PASSPORT", re.compile(r"\b[A-Z]{1,2}\d{7}\b")),
]


@dataclass(frozen=True)
class Redaction:
    text: str
    found: dict[str, int]

    @property
    def changed(self) -> bool:
        return bool(self.found)


class Redactor:
    def redact(self, text: str) -> Redaction:
        found: dict[str, int] = {}
        for rule in _RULES:

            def _sub(m: re.Match[str], rule: _Rule = rule) -> str:
                if rule.validator and not rule.validator(m.group(0)):  # type: ignore[operator]
                    return m.group(0)
                found[rule.label] = found.get(rule.label, 0) + 1
                return f"[{rule.label}]"

            text = rule.pattern.sub(_sub, text)
        return Redaction(text, found)


_default = Redactor()


def redact(text: str) -> str:
    return _default.redact(text).text
