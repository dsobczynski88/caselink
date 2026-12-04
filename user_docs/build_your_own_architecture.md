# Building this architecture for your own system

caselink links a new *case* (a support request) to similar past *tickets* (a corpus). The same pattern works for
any "new record in, similar eligible records out" problem: incident triage, defect deduplication, knowledge-base
lookup. Use these steps to build it for your own system.

## 1. Define the two record types

- **Corpus record** (what you search): an id, a product/group code, text fields (headline, details, workaround,
  ...), and optional release lists such as `releases_affected: [[2, 1, 0]]`.
- **Incoming record** (what you search with): an id, a headline, a product, and a release.

Export the corpus as JSONL, one record per line. Decide up front which fields are text (searched), which are
metadata (filtered), and which are boilerplate ("N/A", "see details") that should be dropped.

## 2. Decide eligibility

Ask: *which corpus records may possibly match this incoming record?* In caselink: same product, and the case's
release is inside the ticket's affected or reported range. Write this as one filter that both search sides use.
If no such rule exists in your domain, filter on product only, or not at all.

Plan a fallback: if too few records pass, relax the strictest part and report that you did.

## 3. Split text for retrieval

Search small, return large. Cut each text field into a *section* (the unit you return) and each section into
overlapping *chunks* (the unit you search). Copy the record's metadata onto every chunk so filters work at chunk
level.

## 4. Index twice

- **Vector index** (embeddings) finds meaning: "sign is dark" ≈ "display shows nothing".
- **Keyword index (BM25)** finds exact tokens: error codes, part names, release numbers.

Index the same chunks in both so their results can be merged.

## 5. Write a small glossary

Collect domain terms written several ways (`bay display unit`, `BDU`, `BDU10H`). Give each concept one canonical
token and a list of aliases. The keyword side adds the token whenever an alias appears, so different wordings
match. Start with the dozen terms that cause real misses.

## 6. Merge the rankings

Use weighted reciprocal rank fusion: each list contributes `weight / (c + rank)` per chunk. It needs no score
calibration between BM25 and vectors. Then map chunks back to sections and group by ticket.

## 7. Normalize incoming records

Make sure each incoming record has the same product and release shape as the corpus, so the filter can compare
them (see `scripts/normalize_cases.py`).

## 8. Evaluate before tuning

Collect a few dozen known case → ticket pairs and measure recall@k. Only then change weights, chunk sizes or
glossary entries, one at a time.

## Mapping to this repository

| Step | File |
|---|---|
| Record fields | `src/rag/ingest/loaders.py`, `src/rag/config.py` |
| Releases | `src/rag/versions.py` |
| Eligibility | `src/rag/retrieval/filters.py` |
| Chunking | `src/rag/ingest/splitters.py` |
| Indexes | `src/rag/ingest/index.py`, `src/rag/retrieval/hybrid.py` |
| Glossary | `src/rag/retrieval/domain_glossary.yaml`, `glossary.py` |
| Entry point | `src/rag/service.py` |

See the [README](../README.md) for the adaptation checklist and the [retrieval design](retrieval_design.md) for
how the pieces fit together.
