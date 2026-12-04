"""Compare retrieval modes for one case on the bundled data (offline, fake embeddings).

Run:  uv run python scripts/case_study.py [case_number]

Modes: keyword only, keyword + release filter, hybrid + release filter. With fake embeddings the vector side is a
repeatable but meaningless order, so the hybrid row only shows the mechanics; use a real embedding model
(see .env.example) to judge vector quality.
"""
import gc
import json
import shutil
import sys
import tempfile
from pathlib import Path

from chromadb.api.client import SharedSystemClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import get_settings
from rag.ingest.index import open_store
from rag.log import setup_logging
from rag.retrieval import BM25Index, MaskedBM25Retriever, case_where, hybrid_retriever, matched_concepts
from rag.service import ingest

TOP = 5


def tickets(docs) -> list[str]:
    seen: list[str] = []
    for d in docs:
        if d.metadata["ticket_key"] not in seen:
            seen.append(d.metadata["ticket_key"])
    return seen[:TOP]


def main(case_number: str) -> None:
    tmp = Path(tempfile.mkdtemp())
    s = get_settings().model_copy(update={"raw_dir": Path("test_data"), "chroma_dir": tmp / "chroma",
                                          "docstore_dir": tmp / "docstore"})
    emb = DeterministicFakeEmbedding(size=32)
    try:
        setup_logging("WARNING")
        ingest(s, emb)
        store = open_store(emb, s)
        index = BM25Index.from_store(store)
        cases = [json.loads(x) for x in Path("test_data/cases.jsonl").open(encoding="utf-8") if x.strip()]
        case = next(c for c in cases if c["case_number"] == case_number)
        query, where = case["headline"], case_where(case["product"], case["release"][0])
        print(f"case {case_number}  release {case['release_raw']!r}\nheadline: {query[:160]}")
        print(f"glossary concepts: {matched_concepts(query)}\n")
        k = s.hybrid_k
        modes = {
            "keyword, no filter": MaskedBM25Retriever(index=index, where=None, k=k).invoke(query),
            "keyword + release filter": MaskedBM25Retriever(index=index, where=where, k=k).invoke(query),
            "hybrid + release filter": hybrid_retriever(store, index, where, k=k,
                                                        weights=(s.bm25_weight, s.vector_weight),
                                                        c=s.rrf_c).invoke(query),
        }
        for name, docs in modes.items():
            print(f"{name:<26} {tickets(docs)}")
    finally:
        SharedSystemClient.clear_system_cache()
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "C-100401")
