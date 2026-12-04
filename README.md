# caselink

A small, self-contained learning project that shows how **retrieval for RAG** works in practice.
It uses a fictional smart-parking system, **ParkSmart**, as the domain: occupancy sensors report whether
parking bays are free, and a support team wants to link each *new support case* to *similar past tickets*.

All data in this repository (tickets, cases, glossary, release numbers) is invented for teaching purposes.

## Documentation

- [user_docs/parksmart_product_overview.md](user_docs/parksmart_product_overview.md): the fictional product
- [user_docs/retrieval_design.md](user_docs/retrieval_design.md): how it works, project layout, setup, quickstart
- [user_docs/build_your_own_architecture.md](user_docs/build_your_own_architecture.md): build this for your own system

## What it teaches

| Idea | Where to look |
|------|---------------|
| Turn raw rows into searchable text; drop boilerplate fields ("See Details", "N/A") | `src/rag/ingest/loaders.py` |
| Parent sections vs. child chunks (search small, return whole sections) | `src/rag/ingest/splitters.py`, `src/rag/retrieval/retriever.py` |
| Vector search with Chroma and a persistent parent docstore | `src/rag/ingest/index.py` |
| Keyword search (BM25) over the same chunks | `src/rag/retrieval/hybrid.py` |
| A domain glossary that adds canonical tokens so different wordings match | `src/rag/retrieval/domain_glossary.yaml`, `glossary.py` |
| Weighted reciprocal rank fusion (RRF) of both result lists | `src/rag/retrieval/hybrid.py` |
| One eligibility rule (product + release range) shared by both searches | `src/rag/retrieval/filters.py` |
| Fallback when too few tickets are release-eligible | `src/rag/service.py` (`retrieve_for_case`) |
| Answer cache, versioned prompts, low-evidence fallback | `cache.py`, `prompts.py`, `chain.py` |

## Data

- `test_data/issues.jsonl` - 40 past tickets (the corpus that is indexed).
- `test_data/cases.jsonl` - 15 incoming cases (headline + normalized product/release).
- Key fields: `ticket_key`, `facility_code` (product code), `headline`, `details`, `releases_affected`,
  `releases_fixed`, `releases_reported`; cases use `case_number`, `release`, `release_raw`.
- `scripts/normalize_cases.py` adds `product` and a parsed `release` to each case (idempotent).
- The `LotView Dashboard` (product code `LV`) is deliberately *not* in the ticket index, so you can see the
  product gate in action.

## Run it

```
uv sync
uv run pytest
uv run python e2e.py
uv run python scripts/case_study.py
```

`e2e.py` is a numbered walkthrough (see [retrieval_design](user_docs/retrieval_design.md)). It runs
offline with fake embeddings; set `USE_REAL_EMBEDDINGS = True` and fill in `.env` (copy `.env.example`) to use
a real embedding model. Question answering is optional: `uv run python -m rag.cli ingest` then
`uv run python -m rag.cli ask "..."` (needs an API key).

## Adapting it to your own use case

The domain-specific parts are kept in a few places. To point the project at a different corpus:

1. **Describe your records.** Export the corpus as JSONL, one record per line, with an id (`ticket_key`), a
   product field (`facility_code`), text fields, and optional release lists such as
   `releases_affected: [[2, 1, 0]]`. List the text, metadata and release fields in `TEXT_FIELDS`,
   `META_FIELDS` and `VERSION_FIELDS` in `src/rag/ingest/loaders.py`. Set `issues_glob` so only corpus files
   are ingested, and add boilerplate patterns to `boilerplate_patterns` in `src/rag/config.py`.
2. **Parse your release labels.** Map label prefixes to product codes in `PRODUCT_PREFIXES` and, if your
   releases look different, adjust `parse_version_label` / `encode_version` in `src/rag/versions.py`.
3. **Define eligibility.** Edit `case_where` in `src/rag/retrieval/filters.py`. It is a normal Chroma `where`
   dict; the BM25 side evaluates the same dict, so there is nothing else to keep in sync. No releases in your
   domain? Return `product_where(...)` only, or `None` for no filter.
4. **Add your custom concepts.** Replace the entries in `src/rag/retrieval/domain_glossary.yaml`: one
   `canonical` token per concept, with `aliases` as regex fragments (word boundaries are added for you). Make
   short acronyms `case_sensitive: true`. Start small: only terms written in several different ways need an
   entry. The glossary tests check that every alias emits its token.
5. **Normalize incoming records.** Follow `scripts/normalize_cases.py` so each incoming case has `headline`,
   `product` and `release` in the same shape as the corpus.
6. **Tune in one place.** Weights, list sizes and thresholds are in `src/rag/config.py` (`bm25_weight`,
   `vector_weight`, `rrf_c`, `hybrid_k`, `chunk_size`, `chunk_overlap`, `min_eligible_issues`) and can be
   overridden from `.env`.
7. **Measure before tuning.** Collect a few dozen known case → ticket pairs and measure recall@k before
   changing weights or growing the glossary.

Then run `uv run pytest` and `uv run python e2e.py` against your data.

## Path to production

The project runs comfortably up to tens of thousands of tickets. The seams for scaling are already in place
(one settings class, one eligibility function, BM25 behind LangChain's `BaseRetriever`, glossary as data,
`service.py` as the only entry point). The main steps:

- **Ingest at scale:** stream records in batches, hash each section so edited tickets are re-embedded and
  unchanged ones skipped, and move the section store to SQLite.
- **Keyword index:** build it once at application start-up; past about 100k chunks, move BM25 to SQLite FTS5
  or OpenSearch with native filters, keeping `bm25_tokens` as the analyzer.
- **Serving:** a thin FastAPI layer that builds the index in a start-up hook and calls `retrieve_for_case`.
- **Quality:** an evaluation set (recall@k), real embeddings, confirmed glossary entries, and a judge prompt
  that receives rank, source and `release_filter_applied`.

## Limitations

- No labelled evaluation pairs, so the weights and thresholds are untuned defaults.
- The offline walkthrough and tests use fake embeddings; quality with a real model is not measured here.
- Release ranges are stored as min/max only, and matching is exact to the patch level, so new patch releases
  often trigger the fallback.
- The BM25 index lives in memory, scans every chunk per query, and must be rebuilt after each ingest or
  glossary change.
- Ingest holds the whole corpus in memory and does not refresh vectors for edited tickets.
- The filter uses Chroma's `where` syntax; another vector store needs a small translator.
- `ask()` (question answering) still uses vector search only.

## Case Study

**Illustrative only.** The tickets and rankings below are hand-written to show *why* each ingredient matters;
they are not output from the bundled data. Run `uv run python scripts/case_study.py` to see real keyword and
hybrid rankings on the bundled corpus (offline, fake embeddings, so the vector side there is not meaningful).

**Incoming case:** "Entrance sign on level 2 is dark after a power cut", product `PS`, release `2.1.000`.

**Mini corpus (5 tickets):**

| Ticket | Product | Affects | Headline | Why it matters |
|---|---|---|---|---|
| PS-A | PS | 2.0 - 2.1 | BDU10H blank after power loss | Right answer, shares few words with the case |
| PS-B | PS | 2.1 | Bay display unit shows no digits after outage | Right answer, different wording |
| PS-C | PS | 1.4 - 1.6 | BDU10H blank after power loss | Same text as PS-A but an old release |
| PS-D | PS | 2.1 | Gate arm stuck after power cut | Shares "power cut" but is a different problem |
| PS-E | LV | 1.4 | Dashboard sign preview dark after power cut | Other product, shares many words |

**Results (top 3, best first):**

| Mode | Result | What went wrong or right |
|---|---|---|
| Vector only, no filter | PS-E, PS-D, PS-C | Matches the *meaning* "dark sign + power cut", but cannot tell products or releases apart; PS-E and PS-C are ineligible. |
| Keyword (BM25) only, no filter | PS-D, PS-E, PS-C | Rewards literal words ("power cut", "dark", "sign"); misses PS-A and PS-B because they say "blank", "no digits" and "BDU10H". |
| Hybrid (BM25 + vector + glossary), no filter | PS-C, PS-A, PS-E | The glossary links "sign" wording to `bay_display_unit`, so PS-A and PS-C rise. Still polluted by PS-C (old release) and PS-E (wrong product). |
| Hybrid + metadata filter (product `PS`, release 2.1.000) | PS-A, PS-B, PS-D | PS-C and PS-E are removed *before* ranking, so every returned ticket is eligible and PS-A and PS-B lead. |

**Takeaways**

- Vector search handles paraphrase but is blind to product and release; keyword search is exact but literal.
- The glossary lets the keyword side connect different names for the same part.
- Merging with RRF keeps tickets that either side ranks highly.
- A metadata filter, applied to both sides, removes impossible matches. If it left fewer than
  `min_eligible_issues` tickets, caselink would keep only the product filter and report
  `release_filter_applied=False`.
