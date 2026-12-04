import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import get_settings
from rag.ingest.index import index_parents, open_docstore, open_store
from rag.ingest.splitters import split_parents
from rag.retrieval.filters import case_where, matches_where, product_where
from rag.versions import encode_version, version_meta

V = encode_version

# key -> metadata, covering each branch of the rule
TICKETS = {
    "AFF": {"facility_code": "PS", **version_meta("releases_affected", [[2, 0, 40], [2, 1, 0]])},
    "REP_ONLY": {"facility_code": "PS", **version_meta("releases_reported", [[2, 2, 100]])},
    "BOTH": {"facility_code": "PS", **version_meta("releases_affected", [[2, 1, 0]]),
             **version_meta("releases_reported", [[2, 2, 0]])},
    "NONE": {"facility_code": "PS"},
    "OTHER_PRODUCT": {"facility_code": "LV", **version_meta("releases_affected", [[2, 0, 40], [2, 1, 0]])},
    "FAR": {"facility_code": "PS", **version_meta("releases_affected", [[3, 0, 0]])},
}


def eligible(where) -> set[str]:
    return {k for k, m in TICKETS.items() if matches_where(m, where)}


def test_case_where_or_semantics():
    assert eligible(case_where("PS", [2, 1, 0])) == {"AFF", "BOTH"}
    assert eligible(case_where("PS", [2, 2, 100])) == {"REP_ONLY"}    # reported-only via the OR branch
    assert eligible(case_where("PS", [2, 2, 0])) == {"BOTH"}          # reported range
    assert eligible(case_where("PS", [2, 0, 40])) == {"AFF"}          # boundary is inclusive
    assert eligible(case_where("PS", [2, 0, 10])) == set()
    assert eligible(case_where("LV", [2, 1, 0])) == {"OTHER_PRODUCT"}  # each product only sees its own tickets
    assert eligible(case_where("XX", [2, 1, 0])) == set()             # product gate


def test_unversioned_ticket_is_never_eligible():
    assert "NONE" not in eligible(case_where("PS", [2, 1, 0]))
    assert eligible(product_where("PS")) == {"AFF", "REP_ONLY", "BOTH", "NONE", "FAR"}


@pytest.mark.parametrize("where", [None, {}])
def test_empty_where_matches_everything(where):
    assert eligible(where) == set(TICKETS)


@pytest.mark.parametrize("where", [
    case_where("PS", [2, 1, 0]), case_where("PS", [2, 2, 100]), case_where("PS", [2, 0, 40]),
    case_where("PS", [2, 0, 10]), case_where("XX", [2, 1, 0]), product_where("PS"),
])
def test_python_predicate_agrees_with_chroma(tmp_path, where):
    s = get_settings().model_copy(update={"chroma_dir": tmp_path / "c", "docstore_dir": tmp_path / "d"})
    store = open_store(DeterministicFakeEmbedding(size=32), s)
    parents = [
        Document(page_content=f"[{k}] headline\n## details\nsensor", metadata={
            "ticket_key": k, "section": "details", "parent_id": f"{k}__details", **m})
        for k, m in TICKETS.items()
    ]
    index_parents(store, open_docstore(s), parents, split_parents(parents, 800, 100))

    chroma_keys = {m["ticket_key"] for m in store.get(where=where, include=["metadatas"])["metadatas"]}

    assert chroma_keys == eligible(where)
