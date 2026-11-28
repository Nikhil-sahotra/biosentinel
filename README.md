# BioSentinel

**A sovereign biosecurity inspection agent built on the [Agentaus](https://agentaus.com.au) API.**

> 🚧 **Work in progress.** BioSentinel is being built layer by layer. See the [roadmap](#roadmap-12-layers) for current status.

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
| 1 | API call | Agentaus client with tests | ⏳ In progress |
| 2 | System prompt | Biosecurity persona and hard rules (cite sources, stay in scope) | 🔜 Planned |
| 3 | RAG | Retrieval over public biosecurity documents, with citations | 🔜 Planned |
| 4 | Streaming | Token-by-token responses in the UI | 🔜 Planned |
| 5 | Memory | Conversation history for each inspection case | 🔜 Planned |
| 6 | Tools | `search_rules`, `classify_image`, `create_hold_request` via function calling | 🔜 Planned |
| 7 | Roles (RBAC) | Officer and Supervisor permissions | 🔜 Planned |
| 8 | Human approval | Approval queue: the agent drafts, a human decides | 🔜 Planned |
| 9 | Guardrails | PII redaction, prompt-injection checks, out-of-scope refusal | 🔜 Planned |
| 10 | Cache + router | Response cache and request routing for cost and latency | 🔜 Planned |
| 11 | Fallback | Retries, timeouts and graceful "I don't know" behaviour | 🔜 Planned |
| 12 | Observability + evals | Request logging and an evaluation set for accuracy and citation quality | 🔜 Planned |

## Tech stack

- **LLM:** Agentaus (OpenAI-style chat completions with function calling)
- **Language:** Python 3.10+
- **Retrieval:** sentence embeddings + a local vector store
- **Vision:** CLIP zero-shot classification with attention-based explanations
- **UI:** Streamlit
- **Quality:** pytest, ruff, GitHub Actions

## Getting started

```bash
git clone https://github.com/Nikhil-sahotra/biosentinel.git
cd biosentinel
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env             # then add your Agentaus API key to .env
pytest -q
```

## Security

- The Agentaus API key is read from a local `.env` file, which is listed in `.gitignore` and never committed.
- Tests fake the HTTP layer, so they run without a key or network access.

## Author

**Nikhil Sahotra**, Master of Computing, Australian National University
Research background in explainable and generalisable computer vision.
