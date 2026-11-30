# BioSentinel

**A sovereign biosecurity inspection agent built on the [Agentaus](https://agentaus.com.au) API.**

> 🚧 **Work in progress.** Core backend (all 12 layers' logic) is built and tested; UI and vision are next. See [docs/PLAN.md](docs/PLAN.md) for the design and status.

---

## The problem

Border biosecurity officers make fast, high-stakes decisions. They need to know the import conditions for a commodity, judge whether something in an inspection photo is a pest, and decide whether to hold a container. The rules are spread across long documents. The data is sensitive and shouldn't leave Australia. An AI that acts on its own, without a human check, isn't acceptable.

## What BioSentinel does

BioSentinel is an AI assistant for inspection officers:

- **Answers import-rule questions with citations.** It retrieves passages from public Australian biosecurity guidance and cites the source for every answer.
- **Triages inspection photos.** An explainable vision tool flags likely pests and shows a heatmap of what the model looked at.
- **Drafts actions, but never takes them alone.** It can draft a container hold request, but a supervisor must approve it before anything happens.
- **Stays sovereign.** Reasoning runs on Agentaus, which keeps data onshore.

Agentaus is the reasoning core. It decides which tool to call using function calling.

## Architecture

```mermaid
flowchart LR
    U[Officer / Supervisor] --> UI[Web UI]
    UI --> G[Guardrails<br/>PII redaction · injection check]
    G --> A[Agent loop]
    A <--> L[Agentaus API<br/>chat + function calling]
    A --> T1[search_rules<br/>RAG over biosecurity docs]
    A --> T2[classify_image<br/>CLIP + attention heatmap]
    A --> T3[create_hold_request]
    T3 --> Q[Approval queue]
    Q -->|Supervisor approves| X[Action recorded]
    A --> O[Logs + evaluation]
```

## Roadmap: 12 layers

Each layer exists because the previous version would fail in a real organisation.

| # | Layer | What it adds | Status |
|---|---|---|---|
| 1 | API call | Agentaus client with tests | ✅ Done |
| 2 | System prompt | Biosecurity persona and hard rules (cite sources, stay in scope) | ✅ Done |
| 3 | RAG | Retrieval over public biosecurity documents, with citations | ✅ Done |
| 4 | Streaming | Token-by-token responses in the UI | 🟡 Validate-then-stream (SSE) |
| 5 | Memory | Conversation history for each inspection case | ✅ Done |
| 6 | Tools | `search_rules`, `classify_image`, `create_hold_request` via function calling | 🟡 2 of 3 tools (`classify_image` next) |
| 7 | Roles (RBAC) | Officer and Supervisor permissions | ✅ Done |
| 8 | Human approval | Approval queue: the agent drafts, a human decides | ✅ Done |
| 9 | Guardrails | PII redaction, prompt-injection checks, out-of-scope refusal | ✅ Done (NER names next) |
| 10 | Cache + router | Response cache and request routing for cost and latency | ✅ Done |
| 11 | Fallback | Retries, timeouts and graceful "I don't know" behaviour | ✅ Done |
| 12 | Observability + evals | Request logging and an evaluation set for accuracy and citation quality | ✅ Traces + live evals |

## Tech stack

- **LLM:** Agentaus (OpenAI-style chat completions with function calling)
- **Language:** Python 3.10+
- **Retrieval:** sentence embeddings + a local vector store
- **Vision:** CLIP zero-shot classification with attention-based explanations
- **API:** FastAPI (stateless, JWT auth), SQLAlchemy (SQLite dev / Postgres prod)
- **UI:** Streamlit (planned)
- **Quality:** pytest, ruff, GitHub Actions

## Getting started

```bash
git clone https://github.com/Nikhil-sahotra/biosentinel.git
cd biosentinel
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env             # then add your Agentaus API key to .env
pytest -q                        # 200 tests, no network needed
```

Run it:

```bash
biosentinel-ingest tests/fixtures/corpus data/index      # build the search index
python -m biosentinel.cli create-user alice officer       # prompts for a password
python -m biosentinel.cli create-user bob supervisor
uvicorn biosentinel.api.app:build_default_app --factory --reload
# open http://127.0.0.1:8000/docs
```

Live checks against Agentaus (uses your key):

```bash
python -m biosentinel.cli ping-llm
RUN_LIVE=1 pytest tests/test_live.py -s
python evals/run_evals.py && python evals/run_evals.py --force-fallback
```

## Security

- The Agentaus API key is read from a local `.env` file, which is listed in `.gitignore` and never committed.
- Tests fake the HTTP layer, so they run without a key or network access.

## Author

**Nikhil Sahotra**, Master of Computing, Australian National University
Research background in explainable and generalisable computer vision.
