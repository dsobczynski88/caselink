from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.stores import BaseStore

from rag.versions import encode_version


def retrieve(store: Chroma, question: str, k: int) -> list[tuple[Document, float]]:
    """Return (chunk, relevance 0..1) pairs, best first."""
    hits = store.similarity_search_with_relevance_scores(question, k=k)
    return sorted(hits, key=lambda h: h[1], reverse=True)


def affects_range(lo: list[int], hi: list[int]) -> dict:
    # Build a metadata filter matching tickets whose affected-release span overlaps [lo, hi].
    # Ticket matches if its earliest affected release <= hi and its latest >= lo.
    # Chroma-specific syntax: the $and/$lte/$gte operators are Chroma's `where` dialect.
    # Other vector stores (e.g. Pinecone, Qdrant, PGVector) use different filter formats,
    # so this function would need adapting if the store changes.
    return {"$and": [
        {"releases_affected_min": {"$lte": encode_version(hi)}},
        {"releases_affected_max": {"$gte": encode_version(lo)}},
    ]}


def group_parents(
    docstore: BaseStore[str, Document],
    hits: list[tuple[Document, float]],
    max_parents: int = 4,
) -> list[tuple[Document, float | None]]:
    """Map child-chunk hits (best first) to (parent section, score) pairs grouped by ticket.

    The score is the best score among a parent's matching child chunks.
    Parents keep hit order (best first). For each ticket, its `details` section is placed first,
    fetched from the docstore when it was not among the hits (it is absent if the validation gate dropped it).
    A details section fetched that way was not a search hit, so its score is None.
    """
    parent_scores: dict[str, float] = {}
    for hit, score in hits:
        pid = hit.metadata["parent_id"]
        parent_scores[pid] = max(score, parent_scores.get(pid, score))
    parent_ids = list(parent_scores)[:max_parents]

    by_ticket: dict[str, list[tuple[Document, float | None]]] = {}
    for pid, parent in zip(parent_ids, docstore.mget(parent_ids)):
        if parent is not None:
            by_ticket.setdefault(parent.metadata["ticket_key"], []).append((parent, parent_scores[pid]))

    ordered: list[tuple[Document, float | None]] = []
    for ticket_key, sections in by_ticket.items():
        if not any(p.metadata["section"] == "details" for p, _ in sections):
            details = docstore.mget([f"{ticket_key}__details"])[0]
            if details is not None:
                ordered.append((details, None))
        ordered.extend(sorted(sections, key=lambda ps: ps[0].metadata["section"] != "details"))
    return ordered


def retrieve_parents(
    store: Chroma,
    docstore: BaseStore[str, Document],
    question: str,
    k: int = 8,
    max_parents: int = 4,
    where: dict | None = None,
) -> list[tuple[Document, float | None]]:
    """Vector search over child chunks, then group into parent sections (see group_parents)."""
    hits = store.similarity_search_with_relevance_scores(question, k=k, filter=where)
    return group_parents(docstore, hits, max_parents)


def retrieve_parents_hybrid(
    retriever: BaseRetriever,
    docstore: BaseStore[str, Document],
    question: str,
    max_parents: int = 4,
) -> list[tuple[Document, float | None]]:
    """Hybrid search (hits carry metadata['rrf_score']), then group into parent sections."""
    hits = [(d, d.metadata["rrf_score"]) for d in retriever.invoke(question)]
    return group_parents(docstore, hits, max_parents)
