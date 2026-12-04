import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import get_settings
from rag.ingest.index import index_parents, open_docstore, open_store
from rag.ingest.splitters import split_parents
from rag.retrieval.filters import case_where
from rag.retrieval.hybrid import BM25Index, MaskedBM25Retriever, hybrid_retriever
from rag.versions import version_meta


def parent(key: str, text: str, affects=None, product="PS") -> Document:
    meta = {"ticket_key": key, "facility_code": product, "section": "details", "parent_id": f"{key}__details"}
    if affects:
        meta.update(version_meta("releases_affected", affects))
    return Document(page_content=f"[{key}] headline\n## details\n{text}", metadata=meta)


@pytest.fixture
def env(tmp_path):
    s = get_settings().model_copy(update={"chroma_dir": tmp_path / "c", "docstore_dir": tmp_path / "d"})
    store = open_store(DeterministicFakeEmbedding(size=32), s)
    parents = [
        parent("PS-OLD", "sensor will not report in Garage Console", [[2, 0, 40]]),
        parent("PS-NEW", "sensor will not report in Garage Console, BDU10H blank", [[2, 2, 0]]),
        parent("PS-OTHER", "gateway power cycle", [[2, 0, 40]]),
        parent("PS-NOVER", "sensor will not report in Garage Console"),
    ]
    index_parents(store, open_docstore(s), parents, split_parents(parents, 800, 100))
    return store, BM25Index.from_store(store)


def keys(docs):
    return [d.metadata["ticket_key"] for d in docs]


def test_bm25_never_returns_ineligible_chunk(env):
    store, index = env
    where = case_where("PS", [2, 0, 40])
    out = MaskedBM25Retriever(index=index, where=where, k=10).invoke("sensor report Garage Console BDU10H")
    assert set(keys(out)) == {"PS-OLD"}  # PS-NEW matches best textually but is out of range


def test_bm25_unfiltered_returns_all_text_matches(env):
    _, index = env
    out = MaskedBM25Retriever(index=index, where=None, k=10).invoke("sensor report Garage Console")
    assert {"PS-OLD", "PS-NEW", "PS-NOVER"} <= set(keys(out))


def test_canonical_token_bridges_wording(env):
    _, index = env
    # query says "bay display unit"; the ticket only says BDU10H -> both carry bay_display_unit
    out = MaskedBM25Retriever(index=index, where=None, k=3).invoke("bay display unit blank")
    assert keys(out)[0] == "PS-NEW"


def test_hybrid_filters_both_sides_dedupes_and_scores(env):
    store, index = env
    where = case_where("PS", [2, 0, 40])
    out = hybrid_retriever(store, index, where, k=10).invoke("sensor report Garage Console")
    assert set(keys(out)) <= {"PS-OLD", "PS-OTHER"}
    ids = [d.metadata["chunk_id"] for d in out]
    assert len(ids) == len(set(ids))
    assert all(d.metadata["rrf_score"] > 0 for d in out)
    assert [d.metadata["rrf_score"] for d in out] == sorted((d.metadata["rrf_score"] for d in out), reverse=True)


def test_weights_scale_the_fused_score(env):
    store, index = env
    q = "sensor report Garage Console BDU10H"
    bm25_only = hybrid_retriever(store, index, None, k=10, weights=(1.0, 0.0)).invoke(q)
    vec_only = hybrid_retriever(store, index, None, k=10, weights=(0.0, 1.0)).invoke(q)
    assert keys(bm25_only)[0] == "PS-NEW"
    top = {d.metadata["ticket_key"]: d.metadata["rrf_score"] for d in bm25_only}
    assert top["PS-NEW"] == pytest.approx(1.0 / 61)           # rank 1 in BM25, weight 1.0, c=60
    assert all(d.metadata["rrf_score"] == pytest.approx(1.0 / (60 + r)) for r, d in enumerate(vec_only, 1))


def test_retrieve_parents_hybrid_groups_by_ticket_with_rrf_scores(tmp_path):
    from rag.retrieval import retrieve_parents_hybrid

    s = get_settings().model_copy(update={"chroma_dir": tmp_path / "c", "docstore_dir": tmp_path / "d"})
    store, docstore = open_store(DeterministicFakeEmbedding(size=32), s), open_docstore(s)
    wa = Document(page_content="[PS-1] headline\n## workaround\nrestart the gateway",
                  metadata={"ticket_key": "PS-1", "facility_code": "PS", "section": "workaround",
                            "parent_id": "PS-1__workaround"})
    ps = [parent("PS-1", "dropped messages on gateway", [[2, 0, 40]]), wa, parent("PS-2", "other", [[3, 0, 0]])]
    index_parents(store, docstore, ps, split_parents(ps, 800, 100))

    retriever = hybrid_retriever(store, BM25Index.from_store(store), case_where("PS", [2, 0, 40]), k=10)
    out = retrieve_parents_hybrid(retriever, docstore, "restart gateway", max_parents=4)

    assert [(d.metadata["ticket_key"], d.metadata["section"]) for d, _ in out][0] == ("PS-1", "details")
    assert {d.metadata["ticket_key"] for d, _ in out} == {"PS-1"}           # PS-2 filtered out
    assert all(isinstance(sc, float) for d, sc in out if d.metadata["section"] == "workaround")
