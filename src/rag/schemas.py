from pydantic import BaseModel, Field


class RAGResponse(BaseModel):
    answer: str
    confidence: str = Field(description="The model's own rating: high, medium or low")
    sources_used: list[str] = Field(default_factory=list, description="chunk_ids cited")
    follow_up: str | None = None


class RAGResult(RAGResponse):
    retrieval_confidence: float = 0.0
