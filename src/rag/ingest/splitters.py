from collections.abc import Iterable
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def split_documents(docs: list[Document], chunk_size: int = 800, overlap: int = 100) -> list[Document]:
    """Split by markdown headers, then by size; add a stable chunk_id = doc_id::section::index."""
    header_splitter = MarkdownHeaderTextSplitter(HEADERS)
    recursive = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Document] = []
    for doc in docs:
        sections = header_splitter.split_text(doc.page_content) or [doc]
        for sec in sections:
            sec.metadata = {**doc.metadata, **sec.metadata}
        chunks.extend(recursive.split_documents(sections))

    counters: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "doc")
        section = chunk.metadata.get("h2") or chunk.metadata.get("h1") or "root"
        i = counters.get((doc_id, section), 0)
        counters[(doc_id, section)] = i + 1
        chunk.metadata.update(section=section, chunk_index=i, chunk_id=f"{doc_id}::{section}::{i}")
    return chunks


def split_parents(parents: Iterable[Document], chunk_size: int = 800, overlap: int = 100) -> list[Document]:
    """Split each section-level parent into child sub-chunks; chunk_id = parent_id__index.

    Children inherit all parent metadata (ticket_key, section, parent_id, release min/max), so
    filters apply at child level and every hit can be mapped back to its parent.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    children: list[Document] = []
    for parent in parents:
        pieces = splitter.split_text(parent.page_content)
        for i, text in enumerate(pieces):
            children.append(Document(
                page_content=text,
                metadata={**parent.metadata, "chunk_index": i,
                          "chunk_id": f"{parent.metadata['parent_id']}__{i}"},
            ))
    return children
