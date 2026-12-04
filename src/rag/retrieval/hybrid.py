from collections import defaultdict

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from .filters import matches_where
from .glossary import bm25_tokens


class BM25Index:
    """BM25 over the child chunks already in Chroma, so both sides rank the same chunk set."""

    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.tokens = [bm25_tokens(d.page_content) for d in docs]
        self.token_sets = [set(t) for t in self.tokens]
        self.bm25 = BM25Okapi(self.tokens)

    @classmethod
    def from_store(cls, store: Chroma) -> "BM25Index":
        got = store.get(include=["documents", "metadatas"])
        return cls([Document(page_content=t, metadata=m) for t, m in zip(got["documents"], got["metadatas"])])


class MaskedBM25Retriever(BaseRetriever):
    """Scores ALL chunks, drops those failing `where`, then returns the top-k eligible ones."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: BM25Index
    where: dict | None = None
    k: int = 20

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        query_tokens = bm25_tokens(query)
        scores = self.index.bm25.get_scores(query_tokens)
        wanted = set(query_tokens)
        # token overlap, not score > 0: BM25Okapi scores terms found in over half the chunks as <= 0
        eligible = [i for i, d in enumerate(self.index.docs)
                    if wanted & self.index.token_sets[i] and matches_where(d.metadata, self.where)]
        return [self.index.docs[i] for i in sorted(eligible, key=lambda i: scores[i], reverse=True)[: self.k]]


class ScoredEnsembleRetriever(EnsembleRetriever):
    """Standard weighted RRF; also copies each fused score into metadata['rrf_score'] for the judge."""

    def weighted_reciprocal_rank(self, doc_lists: list[list[Document]]) -> list[Document]:
        score: dict[str, float] = defaultdict(float)
        for docs, weight in zip(doc_lists, self.weights):
            for rank, d in enumerate(docs, start=1):
                score[d.metadata[self.id_key]] += weight / (rank + self.c)
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "rrf_score": score[d.metadata[self.id_key]]})
            for d in super().weighted_reciprocal_rank(doc_lists)
        ]


def hybrid_retriever(store: Chroma, index: BM25Index, where: dict | None, k: int = 20,
                     weights: tuple[float, float] = (0.5, 0.5), c: int = 60) -> ScoredEnsembleRetriever:
    """Built per query (cheap: the BM25 index is shared); EnsembleRetriever cannot take a per-call filter."""
    return ScoredEnsembleRetriever(
        retrievers=[MaskedBM25Retriever(index=index, where=where, k=k),
                    store.as_retriever(search_kwargs={"k": k, "filter": where})],
        weights=list(weights), c=c, id_key="chunk_id",
    )
