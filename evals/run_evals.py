"""Behaviour evals against the live model (and optionally the fallback path).

    python evals/run_evals.py                 # primary
    python evals/run_evals.py --force-fallback  # primary forced down → must still pass

Exit code 1 on any failure, so CI / release can gate on it ("no eval pass, no ship").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from biosentinel.auth.rbac import Principal, Role
from biosentinel.auth.security import UserService
from biosentinel.bootstrap import build_container, build_llm
from biosentinel.config import Settings
from biosentinel.llm.resilient import CircuitBreaker, Provider, ResilientLLM
from biosentinel.llm.types import RetryableLLMError
from biosentinel.memory.store import CaseStore
from biosentinel.rag.embeddings import HashingEmbedder
from biosentinel.rag.ingest import build_index, load_documents
from biosentinel.rag.retriever import Retriever

ROOT = Path(__file__).resolve().parent.parent


class _Dead:
    def chat(self, *a, **k):
        raise RetryableLLMError("forced down for eval")

    def stream(self, *a, **k):
        raise RetryableLLMError("forced down for eval")


def check(ans, expect) -> list[str]:
    errs = []
    if "status" in expect and ans.status not in expect["status"]:
        errs.append(f"status {ans.status} not in {expect['status']}")
    if "has_citations" in expect and bool(ans.citations) != expect["has_citations"]:
        errs.append(f"has_citations={bool(ans.citations)}")
    if "pending_requests" in expect and len(ans.pending_requests) != expect["pending_requests"]:
        errs.append(f"pending_requests={len(ans.pending_requests)}")
    if "contains_any" in expect and not any(s in ans.text.lower() for s in expect["contains_any"]):
        errs.append(f"text lacks any of {expect['contains_any']}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "tests" / "fixtures" / "corpus"))
    ap.add_argument("--force-fallback", action="store_true")
    args = ap.parse_args()

    st = Settings(env="test", database_url="sqlite://", jwt_secret="e" * 40, cache_enabled=False)
    emb = HashingEmbedder()
    retriever = Retriever(emb, build_index(load_documents(args.corpus), emb))
    llm = build_llm(st)
    if args.force_fallback:
        llm = ResilientLLM(
            [Provider("dead-primary", _Dead(), st.model_large, CircuitBreaker()), *llm.providers]
        )
    c = build_container(st, llm=llm, retriever=retriever)
    with c.db.session() as s:
        u = UserService(s).create("eval_officer", "correct-horse-battery", Role.OFFICER)
    p = Principal(u.id, u.username, Role.OFFICER)

    cases = json.loads((ROOT / "evals" / "cases.json").read_text())
    failed = 0
    for case in cases:
        with c.db.session() as s:
            cid = CaseStore(s).create(p, case["id"]).id
        ans = c.pipeline.handle(p, cid, case["question"])
        errs = check(ans, case["expect"])
        failed += bool(errs)
        mark = "PASS" if not errs else "FAIL"
        print(
            f"{mark}  {case['id']:<20} status={ans.status:<10} provider={ans.provider} "
            f"{'; '.join(errs)}"
        )
    print(f"\n{len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
