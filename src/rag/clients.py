from functools import lru_cache

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import get_settings


@lru_cache
def get_llm() -> BaseChatModel:
    s = get_settings()
    return ChatOpenAI(model=s.chat_model, temperature=0, max_retries=5, timeout=60)


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    base = OpenAIEmbeddings(
        model=s.embed_model,
        api_key=s.embedding_api_key,
        base_url=s.embedding_base_url,
        # non-OpenAI models behind a compatible endpoint expect raw text, not tiktoken token ids
        check_embedding_ctx_length=False,
    )
    store = LocalFileStore(str(s.cache_dir / "embeddings"))
    return CacheBackedEmbeddings.from_bytes_store(base, store, namespace=s.embed_model)
