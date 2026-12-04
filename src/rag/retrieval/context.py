from langchain_core.documents import Document


def format_docs(hits: list[tuple[Document, float]]) -> str:
    return "\n\n".join(f"[{d.metadata['chunk_id']}]\n{d.page_content}" for d, _ in hits)


def format_context(parents: list[Document]) -> str:
    """Render parent sections for the LLM, labelled (ticket_key / section) so answers can cite them."""
    return "\n\n".join(
        f"[{p.metadata['ticket_key']} / {p.metadata['section']}]\n{p.page_content}" for p in parents
    )
