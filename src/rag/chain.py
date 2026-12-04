from langchain_core.language_models import BaseChatModel

from .cache import AnswerCache
from .config import Settings
from .prompts import extract_prompt_version, prompt_path, render_prompt
from .retrieval import format_docs, retrieve
from .schemas import RAGResponse, RAGResult

FALLBACK = RAGResult(
    answer="I don't have supporting evidence in the documents to answer that.",
    confidence="low",
    sources_used=[],
    retrieval_confidence=0.0,
)


class DocumentQA:
    def __init__(self, store, llm: BaseChatModel, settings: Settings, cache: AnswerCache | None = None):
        self.store, self.s, self.cache = store, settings, cache
        self.prompt_file = prompt_path("answer", "v1.0.0")
        self.version = extract_prompt_version(self.prompt_file)
        self.structured = llm.with_structured_output(RAGResponse)

    def ask(self, question: str) -> RAGResult:
        entity = AnswerCache.entity_id(question)
        if self.cache and (cached := self.cache.get(entity, "answer", self.version)):
            return RAGResult(**cached)

        hits = retrieve(self.store, question, self.s.retrieval_k)
        # Gate: weak evidence skips the LLM entirely
        if not hits or hits[0][1] < self.s.min_relevance:
            return FALLBACK

        prompt = render_prompt(self.prompt_file, context=format_docs(hits), question=question)
        resp: RAGResponse = self.structured.invoke(prompt)

        scores = {d.metadata["chunk_id"]: sc for d, sc in hits}
        valid = [i for i in resp.sources_used if i in scores]
        result = RAGResult(
            **{**resp.model_dump(), "sources_used": valid},
            retrieval_confidence=max((scores[i] for i in valid), default=0.0),
        )
        if not valid or result.retrieval_confidence < self.s.min_relevance:
            return FALLBACK

        if self.cache:
            self.cache.put(entity, "answer", self.version, result.model_dump(), {"model": self.s.chat_model})
        return result
