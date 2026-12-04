import logging

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.config import get_settings
from rag.ingest.index import index_parents, open_docstore, open_store
from rag.ingest.splitters import split_parents
from rag.retrieval import BM25Index
from rag.service import retrieve_for_case
from rag.versions import version_meta

EMB = DeterministicFakeEmbedding(size=32)


def parent(key: str, affects=None) -> Document:
    meta = {"ticket_key": key, "facility_code": "PS", "section": "details", "parent_id": f"{key}__details"}
    if affects:
        meta.update(version_meta("releases_affected", affects))
    return Document(page_content=f"[{key}] headline\n## details\nsensor will not report to Garage Console", metadata=meta)


@pytest.fixture
def env(tmp_path):
    def make(min_eligible: int):
        s = get_settings().model_copy(update={
            "chroma_dir": tmp_path / "c", "docstore_dir": tmp_path / "d", "min_eligible_issues": min_eligible})
        store = open_store(EMB, s)
        ps = [parent("PS-A", [[2, 0, 40]]), parent("PS-B", [[2, 0, 40]]), parent("PS-NEW", [[2, 2, 0]]),
              parent("PS-NOVER")]
        index_parents(store, open_docstore(s), ps, split_parents(ps, 800, 100))
        return s, BM25Index.from_store(store)
    return make


def case(**kw) -> dict:
    return {"case_number": "1", "headline": "sensor will not report to Garage Console", "product": "PS",
            "release": [[2, 0, 40]], "release_raw": "PS 2.0.040", **kw}


def ticket_keys(parents):
    return {d.metadata["ticket_key"] for d, _ in parents}


def test_release_filter_applied_when_enough_eligible(env):
    s, index = env(min_eligible=2)
    parents, applied = retrieve_for_case(case(), s, EMB, index)
    assert applied is True
    assert ticket_keys(parents) == {"PS-A", "PS-B"}


def test_falls_back_to_product_filter_and_logs(env, caplog):
    s, index = env(min_eligible=3)  # only 2 eligible for 2.0.040
    with caplog.at_level(logging.INFO, logger="rag.service"):
        parents, applied = retrieve_for_case(case(), s, EMB, index)
    assert applied is False
    assert ticket_keys(parents) == {"PS-A", "PS-B", "PS-NEW", "PS-NOVER"}
    assert "release filter fallback" in caplog.text and "eligible=2 < 3" in caplog.text


def test_other_product_gets_nothing_even_after_fallback(env):
    s, index = env(min_eligible=2)
    parents, applied = retrieve_for_case(case(product="LV", release=[[1, 4, 2]]), s, EMB, index)
    assert parents == [] and applied is False


def test_case_without_parsed_release_uses_product_filter(env):
    s, index = env(min_eligible=2)
    parents, applied = retrieve_for_case(case(release=[]), s, EMB, index)
    assert applied is False and "PS-NEW" in ticket_keys(parents)


def test_case_without_product_returns_nothing(env):
    s, index = env(min_eligible=2)
    assert retrieve_for_case(case(product=None), s, EMB, index) == ([], False)


def test_results_carry_rrf_scores(env):
    s, index = env(min_eligible=2)
    parents, _ = retrieve_for_case(case(), s, EMB, index)
    assert all(isinstance(score, float) and score > 0 for _, score in parents)
