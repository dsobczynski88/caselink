from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    chat_model: str = "gpt-4o-mini"
    # Read from EMBEDDING_MODEL / EMBEDDING_API_KEY / EMBEDDING_BASE_URL (OpenAI-compatible endpoint)
    embed_model: str = Field(default="BAAI/llm-embedder", validation_alias=AliasChoices("EMBEDDING_MODEL", "embed_model"))
    embedding_api_key: SecretStr | None = None
    embedding_base_url: str | None = None
    # off: never read old answers; reuse: read and write; test: read only, raise on a miss
    cache_mode: Literal["off", "reuse", "test"] = "reuse"
    cache_dir: Path = Path("data/cache")
    chroma_dir: Path = Path("chroma")
    raw_dir: Path = Path("data/raw")
    issues_glob: str = "issues*.jsonl"  # only these files are ingested as issues; keeps cases.jsonl out of the index
    retrieval_k: int = 4
    min_relevance: float = 0.4
    docstore_dir: Path = Path("data/docstore")
    chunk_size: int = 800
    chunk_overlap: int = 100
    max_parents: int = 4
    # case -> candidate issues (hybrid search)
    hybrid_k: int = 20              # chunks requested from each side before fusion
    bm25_weight: float = 0.5        # tune on an eval set; jargon-heavy data often prefers >= 0.5
    vector_weight: float = 0.5
    rrf_c: int = 60
    candidate_parents: int = 20     # sections returned per case; generous because a downstream judge filters
    min_eligible_issues: int = 5    # fewer release-eligible issues than this -> drop the release filter
    # regexes (case-insensitive, matched against the whole stripped field) marking a field as boilerplate
    boilerplate_patterns: list[str] = [
        r"^\s*see\s+details\.?\s*$",
        r"^\s*(n/?a|none|tbd|\.|-)\s*$",
    ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
