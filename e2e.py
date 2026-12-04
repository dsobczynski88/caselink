"""End-to-end walkthrough of the hybrid search path: case (headline + release) -> candidate tickets.

Run:  uv run python e2e.py

Offline by default (fake embeddings): the vector side returns a repeatable but meaningless order, while the
BM25 side, the glossary and the eligibility filters behave exactly as they would with a real model.
Everything is written to a temp folder, so chroma/ and data/docstore are never touched.
"""
import gc
import json
import logging
import shutil
import tempfile
from pathlib import Path

from chromadb.api.client import SharedSystemClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.clients import get_embeddings
from rag.config import Settings, get_settings
from rag.ingest.index import open_store
from rag.log import setup_logging
from rag.retrieval import (BM25Index, MaskedBM25Retriever, bm25_tokens, case_where, hybrid_retriever,
                           matched_concepts, matches_where)
from rag.service import ingest, retrieve_for_case

USE_REAL_EMBEDDINGS = False   # True: use the EMBEDDING_* endpoint from .env
CASES_FILE = Path("test_data/cases.jsonl")
TOP = 5                       # rows printed per result list

setup_logging("WARNING")      # ingest logs every dropped boilerplate field at INFO, which is noisy here
logging.getLogger("rag.service").setLevel(logging.INFO)  # but do show the release-filter fallback message


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def show(docs, found_by: dict[str, list] | None = None) -> None:
    """Print the top chunks; for fused results also the RRF score and which side(s) found each chunk."""
    for rank, d in enumerate(docs[:TOP], 1):
        extra = ""
        if found_by:
            sides = [name for name, hits in found_by.items()
                     if d.metadata["chunk_id"] in {h.metadata["chunk_id"] for h in hits}]
            extra = f"rrf={d.metadata['rrf_score']:.4f}  found by: {' + '.join(sides)}"
        print(f"  {rank}. {d.metadata['ticket_key']:<10} {d.metadata['section']:<18} {extra}")


def eligible_tickets(index: BM25Index, where: dict) -> set[str]:
    """Tickets passing a filter: the same check retrieve_for_case uses to decide on the fallback."""
    return {d.metadata["ticket_key"] for d in index.docs if matches_where(d.metadata, where)}


def main(s: Settings) -> None:
    embeddings = get_embeddings() if USE_REAL_EMBEDDINGS else DeterministicFakeEmbedding(size=32)

    heading("Step 1 - Ingest tickets: rows -> sections (parents) -> chunks (children) -> Chroma + docstore")
    # raw_dir is test_data/, but the issues_glob setting ("issues*.jsonl") keeps cases.jsonl out of the index
    print(f"chunks added: {ingest(s, embeddings)}")

    heading("Step 2 - Build the BM25 (keyword) index from the same chunks that are in Chroma")
    store = open_store(embeddings, s)
    index = BM25Index.from_store(store)
    print(f"chunks in the BM25 index: {len(index.docs)}")
    print(f"tickets: {len({d.metadata['ticket_key'] for d in index.docs})}")

    heading("Step 3 - Load the cases and pick three that show the three outcomes")
    cases = [json.loads(line) for line in CASES_FILE.open(encoding="utf-8") if line.strip()]
    indexed_products = {d.metadata.get("facility_code") for d in index.docs}

    def eligible_count(case: dict) -> int:
        if not case["release"]:
            return 0
        return len(eligible_tickets(index, case_where(case["product"], case["release"][0])))

    samples = {
        # also require a glossary match, so step 4 has custom concepts to show
        "release filter applied": next(c for c in cases if c["product"] in indexed_products
                                       and eligible_count(c) >= s.min_eligible_issues
                                       and matched_concepts(c["headline"])),
        "fallback to product filter": next(c for c in cases if c["product"] in indexed_products
                                           and 0 <= eligible_count(c) < s.min_eligible_issues),
        "blocked by product gate": next(c for c in cases if c["product"] not in indexed_products),
    }
    print(f"{len(cases)} cases loaded; min_eligible_issues = {s.min_eligible_issues}")
    for label, c in samples.items():
        print(f"  {label:<28} case {c['case_number']}  {c['release_raw']!r:<40}"
              f" eligible tickets: {eligible_count(c)}")

    heading("Step 4 - Look inside one case: glossary -> filter -> BM25 side, vector side, fused")
    case = samples["release filter applied"]
    headline = case["headline"]
    print(f"headline: {headline[:200]}...")

    # 4a. Custom concepts: aliases matched on the original text add one canonical token each
    tokens = bm25_tokens(headline)
    print(f"\n4a. custom concepts found: {matched_concepts(headline)}")
    print(f"    BM25 query tokens ({len(tokens)}): {tokens}")

    # 4b. Eligibility: ONE filter (Chroma `where` dict) is used by both search sides
    where = case_where(case["product"], case["release"][0])
    print(f"\n4b. filter: {json.dumps(where)}")
    print(f"    eligible tickets: {len(eligible_tickets(index, where))}")

    # 4c. The two sides, separately, then fused with weighted reciprocal rank fusion (RRF)
    bm25_hits = MaskedBM25Retriever(index=index, where=where, k=s.hybrid_k).invoke(headline)
    vector_hits = store.as_retriever(search_kwargs={"k": s.hybrid_k, "filter": where}).invoke(headline)
    fused = hybrid_retriever(store, index, where, k=s.hybrid_k,
                             weights=(s.bm25_weight, s.vector_weight), c=s.rrf_c).invoke(headline)
    print(f"\n4c. BM25 side (top {TOP} of {len(bm25_hits)}):")
    show(bm25_hits)
    print(f"    vector side (top {TOP} of {len(vector_hits)}):")
    show(vector_hits)
    print(f"    fused (top {TOP} of {len(fused)}; chunks found by both sides rise to the top):")
    show(fused, found_by={"bm25": bm25_hits, "vector": vector_hits})
    every_hit = bm25_hits + vector_hits + fused
    print(f"    every hit passes the filter: {all(matches_where(d.metadata, where) for d in every_hit)}")

    heading("Step 5 - The one-call entry point: retrieve_for_case for each sample")
    print("Chunks are mapped back to whole sections and grouped per ticket (best ticket first, its details\n"
          "first), so scores are not strictly descending inside a ticket.")
    for label, case in samples.items():
        print(f"\n[{label}] case {case['case_number']}, {case['release_raw']!r}")
        parents, release_filter_applied = retrieve_for_case(case, s, embeddings, index)
        tickets = {d.metadata["ticket_key"] for d, _ in parents}
        print(f"  release_filter_applied={release_filter_applied}, "
              f"sections={len(parents)}, distinct tickets={len(tickets)}")
        for rank, (doc, score) in enumerate(parents[:TOP], 1):
            # score None = a ticket's details added for context, not itself a search hit
            shown = "added for context" if score is None else f"rrf={score:.4f}"
            print(f"  {rank}. {doc.metadata['ticket_key']:<10} {doc.metadata['section']:<18} {shown}")


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    settings = get_settings().model_copy(
        update={"raw_dir": Path("test_data"), "chroma_dir": tmp / "chroma", "docstore_dir": tmp / "docstore"}
    )
    try:
        main(settings)
    finally:
        # Chroma caches its client (and keeps the files open) until this cache is cleared; matters on Windows
        SharedSystemClient.clear_system_cache()
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
