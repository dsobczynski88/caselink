import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import get_settings
from rag.ingest.index import index_parents, open_docstore, open_store
from rag.ingest.splitters import split_parents
from rag.retrieval import affects_range, format_context, retrieve_parents


def parent(key: str, section: str, text: str, **meta) -> Document:
    return Document(
        page_content=f"[{key}] headline\n## {section}\n{text}",
        metadata={"ticket_key": key, "section": section, "parent_id": f"{key}__{section}", **meta},
    )


@pytest.fixture
def env(tmp_path):
    s = get_settings().model_copy(
        update={"chroma_dir": tmp_path / "chroma", "docstore_dir": tmp_path / "docstore"}
    )
    store = open_store(DeterministicFakeEmbedding(size=32), s)
    docstore = open_docstore(s)

    def load(parents: list[Document]) -> None:
        index_parents(store, docstore, parents, split_parents(parents, 800, 100))

    return store, docstore, load


def keys(pairs):
    return [(d.metadata["ticket_key"], d.metadata["section"]) for d, _ in pairs]


def test_details_is_prepended_when_only_another_section_matches(env):
    store, docstore, load = env
    wa = parent("PS-1", "workaround", "restart the gateway")
    load([parent("PS-1", "details", "dropped messages"), wa, parent("PS-2", "details", "other")])

    out = retrieve_parents(store, docstore, wa.page_content, k=1)

    assert keys(out) == [("PS-1", "details"), ("PS-1", "workaround")]


def test_scores_reported_and_none_for_fetched_details(env):
    store, docstore, load = env
    wa = parent("PS-1", "workaround", "restart the gateway")
    load([parent("PS-1", "details", "dropped messages"), wa])

    (details, details_score), (section, section_score) = retrieve_parents(store, docstore, wa.page_content, k=1)

    assert details.metadata["section"] == "details" and details_score is None
    assert section.metadata["section"] == "workaround" and isinstance(section_score, float)


def test_parent_score_is_best_of_its_child_hits(env):
    store, docstore, load = env
    load([parent("PS-1", "details", "word " * 600)])  # several children, one parent

    ((_, score),) = retrieve_parents(store, docstore, "word", k=10)
    best = max(s for _, s in store.similarity_search_with_relevance_scores("word", k=10))

    assert score == best


def test_details_not_duplicated_when_already_retrieved(env):
    store, docstore, load = env
    load([parent("PS-1", "details", "dropped messages"), parent("PS-1", "workaround", "restart")])

    out = retrieve_parents(store, docstore, "anything", k=10)

    assert keys(out).count(("PS-1", "details")) == 1
    assert keys(out)[0] == ("PS-1", "details")


def test_parents_are_deduplicated_across_child_hits(env):
    store, docstore, load = env
    load([parent("PS-1", "details", "word " * 600)])  # splits into several children

    out = retrieve_parents(store, docstore, "word", k=10)

    assert len(out) == 1


def test_ticket_without_stored_details_does_not_fail(env):
    store, docstore, load = env
    wa = parent("PS-1", "workaround", "restart the gateway")  # details was dropped by the gate
    load([wa])

    assert keys(retrieve_parents(store, docstore, wa.page_content, k=1)) == [("PS-1", "workaround")]


def test_max_parents_caps_the_search_results(env):
    store, docstore, load = env
    load([parent(f"PS-{i}", "headline", f"item {i}") for i in range(6)])

    assert len(retrieve_parents(store, docstore, "item", k=10, max_parents=2)) == 2


def test_release_filter_applies_to_child_hits(env):
    store, docstore, load = env
    load([
        parent("PS-OLD", "details", "bus", releases_affected_min=2_000_040, releases_affected_max=2_000_042),
        parent("PS-NEW", "details", "bus", releases_affected_min=3_000_000, releases_affected_max=3_000_005),
        parent("PS-NONE", "details", "bus"),  # no release data: excluded by any release filter
    ])

    out = retrieve_parents(store, docstore, "bus", k=10, where=affects_range([2, 0, 0], [2, 0, 50]))

    assert keys(out) == [("PS-OLD", "details")]


def test_affects_range_matches_overlap_only():
    f = affects_range([2, 0, 40], [2, 0, 50])
    assert f == {"$and": [
        {"releases_affected_min": {"$lte": 2_000_050}},
        {"releases_affected_max": {"$gte": 2_000_040}},
    ]}


def test_format_context_labels_each_section():
    text = format_context([parent("PS-1", "details", "a"), parent("PS-1", "workaround", "b")])
    assert text.startswith("[PS-1 / details]\n[PS-1] headline")
    assert "\n\n[PS-1 / workaround]\n" in text
    assert format_context([]) == ""
