from typing import cast

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from rag.chain import DocumentQA
from rag.config import get_settings


class FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def similarity_search_with_relevance_scores(self, q, k):
        return self.hits


class ExplodingLLM:
    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        raise AssertionError("LLM must not be called")


def test_weak_evidence_falls_back_without_llm_call():
    doc = Document(page_content="x", metadata={"chunk_id": "d::root::0"})
    qa = DocumentQA(FakeStore([(doc, 0.1)]), cast(BaseChatModel, ExplodingLLM()), get_settings())
    result = qa.ask("anything")
    assert result.sources_used == []
    assert result.retrieval_confidence == 0.0
