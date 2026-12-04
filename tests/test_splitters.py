from langchain_core.documents import Document

from rag.ingest.splitters import split_documents


def test_chunk_ids_are_stable_and_unique():
    doc = Document(page_content="# A\n" + "word " * 400 + "\n## B\n" + "text " * 400, metadata={"doc_id": "d"})
    first = [c.metadata["chunk_id"] for c in split_documents([doc])]
    second = [c.metadata["chunk_id"] for c in split_documents([doc])]
    assert first == second
    assert len(first) == len(set(first)) > 1
