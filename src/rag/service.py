import logging

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .cache import AnswerCache
from .chain import DocumentQA
from .clients import get_embeddings, get_llm
from .config import Settings, get_settings
from .ingest.index import index_parents, open_docstore, open_store
from .ingest.loaders import load_parents
from .ingest.splitters import split_parents
from .retrieval import (BM25Index, case_where, format_context, hybrid_retriever, matches_where, product_where,
                        retrieve_parents, retrieve_parents_hybrid)
from .schemas import RAGResult

logger = logging.getLogger(__name__)


def ingest(settings: Settings | None = None, embeddings: Embeddings | None = None) -> int:
    """Load -> validation gate -> parent sections -> child chunks -> Chroma + docstore. Returns children added."""
    s = settings or get_settings()
    store = open_store(embeddings or get_embeddings(), s)
    parents = list(load_parents(s.raw_dir, s.boilerplate_patterns, s.issues_glob))
    children = split_parents(parents, s.chunk_size, s.chunk_overlap)
    return index_parents(store, open_docstore(s), parents, children)


def retrieve_context(question: str, where: dict | None = None, settings: Settings | None = None,
                     embeddings: Embeddings | None = None) -> str:
    """Search children, expand to parent sections (details prepended per ticket), format for the LLM."""
    s = settings or get_settings()
    store = open_store(embeddings or get_embeddings(), s)
    parents = retrieve_parents(store, open_docstore(s), question, k=s.retrieval_k * 2,
                               max_parents=s.max_parents, where=where)
    return format_context([p for p, _ in parents])


def retrieve_for_case(
    case: dict,
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    index: BM25Index | None = None,
) -> tuple[list[tuple[Document, float | None]], bool]:
    """Hybrid search for tickets similar to a case, limited to tickets eligible for its product and release.

    Returns (parent sections with their RRF score, release_filter_applied).
    If fewer than `min_eligible_issues` tickets pass the release rule, the release filter is dropped, the
    product filter is kept, and the event is logged; the flag is then False so a downstream
    judge knows release eligibility was not enforced. Pass a prebuilt `index` to avoid rebuilding BM25 per call.
    """
    s = settings or get_settings()
    product, versions = case.get("product"), case.get("release")
    if not product:
        logger.warning("case %s has no product; returning no candidates", case.get("case_number"))
        return [], False

    store = open_store(embeddings or get_embeddings(), s)
    index = index or BM25Index.from_store(store)

    where, applied = product_where(product), False
    if versions:
        version_where = case_where(product, versions[0])
        eligible = {d.metadata["ticket_key"] for d in index.docs if matches_where(d.metadata, version_where)}
        if len(eligible) >= s.min_eligible_issues:
            where, applied = version_where, True
        else:
            logger.info("release filter fallback: case=%s release=%s eligible=%d < %d; using product filter only",
                        case.get("case_number"), case.get("release_raw"), len(eligible),
                        s.min_eligible_issues)
    else:
        logger.info("case %s has no parsed release; using product filter only", case.get("case_number"))

    retriever = hybrid_retriever(store, index, where, k=s.hybrid_k,
                                 weights=(s.bm25_weight, s.vector_weight), c=s.rrf_c)
    parents = retrieve_parents_hybrid(retriever, open_docstore(s), case["headline"], s.candidate_parents)
    return parents, applied


def ask(question: str, settings: Settings | None = None) -> RAGResult:
    s = settings or get_settings()
    store = open_store(get_embeddings(), s)
    cache = AnswerCache(s.cache_dir / "answers", s.cache_mode)
    return DocumentQA(store, get_llm(), s, cache).ask(question)
