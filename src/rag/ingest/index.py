from langchain_chroma import Chroma
from langchain_classic.storage import LocalFileStore, create_kv_docstore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.stores import BaseStore

from ..config import Settings


def open_docstore(settings: Settings) -> BaseStore[str, Document]:
    """Persistent key-value store for parent sections, keyed by parent_id."""
    settings.docstore_dir.mkdir(parents=True, exist_ok=True)
    return create_kv_docstore(LocalFileStore(str(settings.docstore_dir)))


def open_store(embeddings: Embeddings, settings: Settings) -> Chroma:
    return Chroma(
        collection_name="docs",
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def index_chunks(store: Chroma, chunks: list[Document]) -> int:
    """Idempotent: only chunks whose chunk_id is not stored yet are embedded. Returns the number added."""
    existing = set(store.get(include=[])["ids"])
    new = [c for c in chunks if c.metadata["chunk_id"] not in existing]
    if new:
        store.add_documents(new, ids=[c.metadata["chunk_id"] for c in new])
    return len(new)


def index_parents(store: Chroma, docstore: BaseStore[str, Document],
                  parents: list[Document], children: list[Document]) -> int:
    """Write parents to the docstore (overwrite is safe) and embed children. Returns children added."""
    docstore.mset([(p.metadata["parent_id"], p) for p in parents])
    return index_chunks(store, children)
