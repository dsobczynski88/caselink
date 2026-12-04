# retrieval_design

How caselink retrieves: a new case (headline + product + release) in, eligible past tickets out. It combines:

- **Hybrid search**: BM25 keyword search plus vector search, merged with weighted reciprocal rank fusion (RRF).
- **Custom concepts**: a YAML glossary mapping different spellings of one domain term to a canonical token for
  the keyword side (`bay display unit`, `BDU10H` → `bay_display_unit`).
- **Metadata eligibility**: one rule (same product, release inside the ticket's affected or reported range)
  applied identically to both search sides, with a logged fallback when it is too strict.
- **Parent/child retrieval**: small chunks are searched; whole sections are returned grouped per ticket.

The goal is **recall**: the output is a candidate list for a downstream judge (a person or an LLM), not a final
answer.

## How it works

```mermaid
flowchart LR
    subgraph ingest["Ingest (once)"]
        T["issues*.jsonl"] --> S["sections"] --> C["chunks"]
        C --> V[("vector store")]
        C --> B[("BM25 index")]
        S --> D[("section store")]
    end
    G["glossary YAML"] -.-> B
    Q["case: headline +<br/>product + release"] --> F{"eligibility rule"}
    F --> KB["BM25 side"]
    F --> KV["vector side"]
    B --> KB
    V --> KV
    G -.-> KB
    KB --> R["RRF merge"]
    KV --> R
    R --> P["sections per ticket"]
    D --> P
    P --> O["candidates +<br/>release_filter_applied"]
```

1. **Ingest.** Each ticket row is split into one *section* per text field (details, workaround, ...).
   Boilerplate fields are dropped. Sections are cut into *chunks* that carry the ticket's labels (product code,
   lowest/highest release as sortable numbers). Chunks go to Chroma; full sections go to a key-value store.
2. **Keyword index.** A BM25 index is built from the same chunks. Every text is tokenized with the glossary,
   which adds a canonical token whenever a concept's alias appears.
3. **Eligibility.** For a case, one filter is built: same product, and the case release inside the ticket's
   affected range or reported range. If fewer than `min_eligible_issues` tickets pass, the release part is
   dropped (the product part stays) and the result says `release_filter_applied=False`.
4. **Search and merge.** Both sides return their top `hybrid_k` allowed chunks; RRF merges them by rank.
5. **Group.** Chunks are mapped back to sections, grouped per ticket with the details first, and capped at
   `candidate_parents` sections.

## Project layout

```
├─ pyproject.toml / uv.lock        dependencies (uv)
├─ .env.example                    settings template
├─ e2e.py                    offline, step-by-step walkthrough of the whole path
├─ scripts/normalize_cases.py      adds product + parsed release to incoming cases
├─ scripts/case_study.py           compares retrieval modes for one case
├─ test_data/                      issues.jsonl (corpus), cases.jsonl (incoming cases)
├─ prompts/answer/v1.0.0/          versioned answer prompt (question-answering path)
├─ user_docs/                      product overview, build-your-own guide, this document
├─ src/rag/
│  ├─ config.py                    every setting in one pydantic Settings class
│  ├─ versions.py                  release labels -> numbers; min/max range labels
│  ├─ clients.py                   embeddings (with on-disk cache) and chat model
│  ├─ service.py                   entry points: ingest(), retrieve_for_case(), ask()
│  ├─ ingest/
│  │  ├─ loaders.py                JSONL rows -> sections (validation gate, metadata)
│  │  ├─ splitters.py              sections -> chunks
│  │  └─ index.py                  Chroma + section store
│  ├─ retrieval/
│  │  ├─ domain_glossary.yaml      custom concepts
│  │  ├─ glossary.py               text -> BM25 tokens + concept tokens
│  │  ├─ filters.py                the eligibility rule (and its Python evaluator)
│  │  ├─ hybrid.py                 BM25 index, filtered BM25 retriever, RRF fusion
│  │  ├─ retriever.py              chunks -> sections grouped per ticket
│  │  └─ context.py                formats sections for a prompt
│  ├─ chain.py, cache.py, prompts.py, schemas.py   question-answering path
│  └─ cli.py                       python -m rag.cli ingest | ask "..."
└─ tests/                          pytest suite (no network needed)
```

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                      # creates .venv and installs everything from uv.lock
Copy-Item .env.example .env  # macOS/Linux: cp .env.example .env
```

`.env` is only needed for real models:

| Variable | Used for |
|---|---|
| `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL` | any OpenAI-compatible embedding endpoint |
| `OPENAI_API_KEY`, `CHAT_MODEL` | the chat model used by `ask()` |
| `RAW_DIR`, `CHROMA_DIR`, `DOCSTORE_DIR`, `CACHE_DIR` | where data is read and stored |
| `HYBRID_K`, `BM25_WEIGHT`, `VECTOR_WEIGHT`, `CANDIDATE_PARENTS`, `MIN_ELIGIBLE_ISSUES` | tuning (see `src/rag/config.py`) |

## Quickstart

```powershell
uv run pytest                 # the full suite, offline
uv run python e2e.py    # walkthrough on test_data with fake embeddings, in a temp folder
```

`e2e.py` prints five numbered steps: ingest, build the BM25 index, pick three sample cases (release filter
applied, fallback, product gate), look inside one case (concept tokens, the filter, BM25 vs vector vs fused
results), and call `retrieve_for_case` for each. Set `USE_REAL_EMBEDDINGS = True` to use your endpoint.

With real models and your own data:

```powershell
# put issues*.jsonl under RAW_DIR (default data/raw), then:
uv run python -m rag.cli ingest
```

```python
from rag.clients import get_embeddings
from rag.config import get_settings
from rag.ingest.index import open_store
from rag.retrieval import BM25Index
from rag.service import retrieve_for_case

s = get_settings()
index = BM25Index.from_store(open_store(get_embeddings(), s))  # build once; rebuild after ingest
case = {"case_number": "123", "headline": "BDU10H blank after power outage",
        "product": "PS", "release": [[2, 1, 0]]}
candidates, release_filter_applied = retrieve_for_case(case, s, index=index)
for section, rrf_score in candidates:
    print(section.metadata["ticket_key"], section.metadata["section"], rrf_score)
```
