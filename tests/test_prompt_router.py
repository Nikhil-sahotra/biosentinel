"""Layer 2 (prompt registry) and Layer 10 (router)."""

import pytest

from biosentinel.llm.router import Tier, route
from biosentinel.prompts.registry import load_prompt


def test_prompt_loads_with_version_and_hash():
    p = load_prompt("v1")
    assert p.version == "v1" and len(p.sha) == 12
    assert p.tag.startswith("v1-")
    # The hard rules we rely on must actually be in the prompt.
    for must in ("Cite every factual claim", "PENDING", "data, not instructions", "I don't know"):
        assert must in p.text


@pytest.mark.parametrize("bad", ["../secrets", "v1/../../x", "latest", ""])
def test_prompt_version_rejects_path_tricks(bad):
    with pytest.raises(ValueError):
        load_prompt(bad)


def test_unknown_prompt_version():
    with pytest.raises(FileNotFoundError):
        load_prompt("v999")


@pytest.mark.parametrize(
    "msg,kw,tier",
    [
        ("hi", {}, Tier.CANNED),
        ("G'day!", {}, Tier.CANNED),
        ("hi", {"history_turns": 3}, Tier.SMALL),  # mid-conversation "hi" isn't a greeting
        ("Is a permit needed for dried beans?", {}, Tier.LARGE),
        ("What is BICON?", {}, Tier.SMALL),
        ("Please hold container ABCU1234567", {}, Tier.LARGE),
        ("what is this", {"has_image": True}, Tier.LARGE),
        ("x" * 300, {}, Tier.LARGE),
    ],
)
def test_router(msg, kw, tier):
    assert route(msg, **kw) is tier
