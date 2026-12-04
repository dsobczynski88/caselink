import json
import logging
import re

from rag.config import get_settings
from rag.ingest.loaders import load_parents, row_to_parents, validation_gate

PATTERNS = [re.compile(p, re.I) for p in get_settings().boilerplate_patterns]


def row(**overrides):
    base = {
        "ticket_key": "PS-1",
        "headline": "Gateway errors",
        "details": "Dropped messages on the gateway",
        "actions_taken": "See Details",
        "observed_result": "  ",
        "workaround": "N/A",
        "labels": ["a", "b"],
        "releases_affected": [[2, 0, 40], [2, 0, 42]],
    }
    base.update(overrides)
    return base


def test_gate_drops_boilerplate_and_logs_it(caplog):
    with caplog.at_level(logging.INFO, logger="rag.ingest.loaders"):
        kept = validation_gate(row(), PATTERNS, "PS-1")

    assert kept == {"headline": "Gateway errors", "details": "Dropped messages on the gateway"}
    assert "dropped PS-1.actions_taken" in caplog.text
    assert "dropped PS-1.workaround" in caplog.text
    assert "observed_result" not in caplog.text  # empty fields are skipped silently


def test_gate_keeps_text_that_merely_contains_boilerplate():
    kept = validation_gate(row(actions_taken="See Details of step 3 for more"), PATTERNS, "PS-1")
    assert "actions_taken" in kept


def test_ticket_with_only_boilerplate_yields_no_parents(caplog):
    r = row(headline="n/a", details="See Details", actions_taken="none", workaround="-")
    with caplog.at_level(logging.WARNING, logger="rag.ingest.loaders"):
        assert row_to_parents(r, "x.jsonl", 0, PATTERNS) == []
    assert "No usable sections" in caplog.text


def test_row_to_parents_ids_content_and_metadata():
    parents = row_to_parents(row(), "x.jsonl", 0, PATTERNS)

    assert [p.metadata["parent_id"] for p in parents] == ["PS-1__headline", "PS-1__details"]
    details = parents[1]
    assert details.page_content == "[PS-1] Gateway errors\n## details\nDropped messages on the gateway"
    assert details.metadata["ticket_key"] == "PS-1"
    assert details.metadata["section"] == "details"
    assert details.metadata["labels"] == "a, b"  # Chroma metadata must be scalar
    assert details.metadata["releases_affected_min"] == 2_000_040
    assert details.metadata["releases_affected_max"] == 2_000_042
    assert not any(isinstance(v, (list, dict)) for v in details.metadata.values())


def test_missing_ticket_key_gets_synthetic_id():
    parents = row_to_parents(row(ticket_key=None), "data/t.jsonl", 7, PATTERNS)
    assert parents[0].metadata["ticket_key"] == "t-7"


def test_load_parents_reads_every_jsonl(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps(row()) + "\n\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text(json.dumps(row(ticket_key="PS-2")) + "\n", encoding="utf-8")

    parents = load_parents(tmp_path, get_settings().boilerplate_patterns)

    assert {p.metadata["ticket_key"] for p in parents} == {"PS-1", "PS-2"}


def test_load_parents_glob_skips_other_files(tmp_path):
    (tmp_path / "issues.jsonl").write_text(json.dumps(row()) + "\n", encoding="utf-8")
    (tmp_path / "cases.jsonl").write_text(json.dumps(row(ticket_key="CASE-1")) + "\n", encoding="utf-8")
    settings = get_settings()

    parents = load_parents(tmp_path, settings.boilerplate_patterns, settings.issues_glob)

    assert {p.metadata["ticket_key"] for p in parents} == {"PS-1"}
