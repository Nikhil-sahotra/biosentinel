"""Layer 10 (part 2): pick a model tier by difficulty. Rule-based, deterministic, testable."""

from __future__ import annotations

import re
from enum import Enum

_GREETING = re.compile(
    r"^\s*(hi|hello|hey|g'?day|thanks|thank you|cheers|good (morning|afternoon|evening))\W*$",
    re.IGNORECASE,
)
# Signals that the turn will need tools or multi-step reasoning.
_COMPLEX = re.compile(
    r"\b(hold|container|approve|draft|compare|why|explain|photo|image|pest|"
    r"classify|treatment|permit|step)\b",
    re.IGNORECASE,
)


class Tier(str, Enum):
    CANNED = "canned"  # no model call at all
    SMALL = "small"
    LARGE = "large"


CANNED_GREETING = (
    "G'day. I can help with import conditions, inspection photo triage, "
    "and drafting hold requests. What are you inspecting?"
)


def route(message: str, *, has_image: bool = False, history_turns: int = 0) -> Tier:
    if has_image:
        return Tier.LARGE
    if _GREETING.match(message) and history_turns == 0:
        return Tier.CANNED
    if _COMPLEX.search(message) or len(message) > 280 or history_turns > 6:
        return Tier.LARGE
    return Tier.SMALL
