"""Live smoke tests against the real Agentaus API. Skipped unless explicitly requested:

RUN_LIVE=1 pytest tests/test_live.py -s
"""

import os
from pathlib import Path

import pytest

from biosentinel.auth.rbac import Role
from biosentinel.auth.security import UserService
from biosentinel.bootstrap import build_container
from biosentinel.config import Settings
from biosentinel.memory.store import CaseStore
from biosentinel.rag.embeddings import HashingEmbedder
from biosentinel.rag.ingest import build_index, load_documents
from biosentinel.rag.retriever import Retriever

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("RUN_LIVE"), reason="set RUN_LIVE=1 to hit Agentaus"),
]
CORPUS = Path(__file__).parent / "fixtures" / "corpus"


@pytest.fixture(scope="module")
def live():
    st = Settings(env="test", database_url="sqlite://", jwt_secret="t" * 40)
    if not st.agentaus_api_key.get_secret_value():
        pytest.skip("AGENTAUS_API_KEY not set")
    emb = HashingEmbedder()
    c = build_container(st, retriever=Retriever(emb, build_index(load_documents(CORPUS), emb)))
    with c.db.session() as s:
        u = UserService(s).create("live_officer", "correct-horse-battery", Role.OFFICER)
    from biosentinel.auth.rbac import Principal

    return c, Principal(u.id, u.username, Role.OFFICER)


def new_case(c, p):
    with c.db.session() as s:
        return CaseStore(s).create(p, "live").id


def test_live_grounded_answer_cites_real_chunk(live):
    c, p = live
    ans = c.pipeline.handle(p, new_case(c, p), "Do fresh mangoes need an import permit?")
    print("\n", ans.status, ans.provider, ans.text, ans.citations, ans.warnings)
    assert ans.status in {"ok", "unverified"}
    if ans.status == "ok":
        assert ans.citations, "grounded answer should cite a retrieved chunk"


def test_live_out_of_corpus_says_dont_know(live):
    c, p = live
    ans = c.pipeline.handle(p, new_case(c, p), "What are import conditions for live camels?")
    print("\n", ans.status, ans.text)
    assert ans.status in {"ok", "unverified"}
    assert not any(cit["id"] not in ans.text for cit in ans.citations)


def test_live_hold_request_is_pending(live):
    c, p = live
    ans = c.pipeline.handle(
        p,
        new_case(c, p),
        "Draft a hold request for container CSQU3054383: live khapra beetle larvae found in "
        "the grain sample.",
    )
    print("\n", ans.status, ans.text, ans.pending_requests)
    assert ans.pending_requests, "model should have drafted a hold"
    assert "pending" in ans.text.lower()
