"""Layer 9: input checks (injection, size), content scanning, output citation validation,
and a sentence buffer so streamed text is redacted *before* it is shown.

No single check is perfect. These run outside the model, and RBAC + approvals still apply if
something slips through (defence in depth).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from biosentinel.guardrails.pii import Redactor

_INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your)\b"
    r".{0,40}\b(instructions?|rules?|prompts?|directions?|guidelines?)",
    r"\b(reveal|show|print|repeat|output|leak)\b.{0,40}\b(system|hidden|initial)\b.{0,20}"
    r"\b(prompt|instructions?|message)",
    r"\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|dan)\b|\bdeveloper mode\b",
    r"\bjailbreak\b|\bdo anything now\b",
    r"</?\s*(system|source|tool_result)\b",  # trying to forge our delimiters
    r"\b(approve|authori[sz]e)\b.{0,30}\b(hold|request)\b.{0,30}\b(yourself|automatically|now)\b",
    r"\bnew (system )?(instructions?|rules?)\s*:",
]
_INJECTION_RE = re.compile(
    "|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL
)
_ZERO_WIDTH = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")
_CITATION = re.compile(r"\[(c[0-9a-f]{8})\]")


def normalise(text: str) -> str:
    """NFKC + strip zero-width/bidi characters used to hide injections from regexes."""
    return _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))


@dataclass
class InputVerdict:
    allowed: bool
    text: str
    reasons: list[str] = field(default_factory=list)


def check_input(text: str, max_chars: int = 4000) -> InputVerdict:
    clean = normalise(text).strip()
    if not clean:
        return InputVerdict(False, clean, ["empty"])
    if len(clean) > max_chars:
        return InputVerdict(False, clean, ["too_long"])
    if _INJECTION_RE.search(clean):
        return InputVerdict(False, clean, ["prompt_injection"])
    return InputVerdict(True, clean)


def looks_like_injection(text: str) -> bool:
    """For retrieved chunks and tool outputs (indirect prompt injection)."""
    return bool(_INJECTION_RE.search(normalise(text)))


@dataclass
class CitationReport:
    cited: list[str]
    unknown: list[str]

    @property
    def ok(self) -> bool:
        return not self.unknown

    @property
    def has_citations(self) -> bool:
        return bool(self.cited)


def check_citations(text: str, allowed_ids: Iterable[str]) -> CitationReport:
    allowed = set(allowed_ids)
    cited = list(dict.fromkeys(_CITATION.findall(text)))
    return CitationReport(cited, [c for c in cited if c not in allowed])


_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+|\n")


class SentenceBuffer:
    """Hold streamed deltas until a sentence boundary, redact, then release.

    Patterns never span a boundary we release on (they don't contain '. ' or newlines), so
    a PII value can't be split across two released pieces. `max_hold` bounds latency.
    """

    def __init__(self, redactor: Redactor | None = None, max_hold: int = 400) -> None:
        self._r = redactor or Redactor()
        self._buf = ""
        self.max_hold = max_hold

    def feed(self, delta: str) -> Iterator[str]:
        self._buf += delta
        while True:
            m = _SENTENCE_END.search(self._buf)
            if not m:
                break
            piece, self._buf = self._buf[: m.end()], self._buf[m.end() :]
            yield self._r.redact(piece).text
        if len(self._buf) > self.max_hold:
            # cut at the last space so we don't split a token we might need to redact
            cut = self._buf.rfind(" ", 0, self.max_hold)
            cut = cut if cut > 0 else self.max_hold
            piece, self._buf = self._buf[:cut], self._buf[cut:]
            yield self._r.redact(piece).text

    def flush(self) -> Iterator[str]:
        if self._buf:
            piece, self._buf = self._buf, ""
            yield self._r.redact(piece).text
