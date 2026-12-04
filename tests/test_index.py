from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import get_settings
from rag.ingest.index import index_chunks, open_store


def test_persist_reload_and_idempotent(tmp_path):
    s = get_settings().model_copy(update={"chroma_dir": tmp_path})
    emb = DeterministicFakeEmbedding(size=16)
    chunks = [Document(page_content=f"t{i}", metadata={"chunk_id": f"d::r::{i}"}) for i in range(3)]

    assert index_chunks(open_store(emb, s), chunks) == 3
    reloaded = open_store(emb, s)
    assert len(reloaded.get()["ids"]) == 3
    assert index_chunks(reloaded, chunks) == 0
