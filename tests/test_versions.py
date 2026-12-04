import json
from pathlib import Path

import pytest

from rag.versions import parse_version_label

DATA = Path(__file__).parent.parent / "test_data"


@pytest.mark.parametrize("label, expected", [
    ("ParkSmart Platform 2.1.100", ("PS", [2, 1, 100])),
    ("ParkSmart 2.2.001", ("PS", [2, 2, 1])),
    ("PS 2.2.001", ("PS", [2, 2, 1])),
    ("LotView Dashboard 1.4.2", ("LV", [1, 4, 2])),
    ("PS Cloud 2.0", (None, [2, 0])),
    ("PS Future", (None, None)),
    ("PS Fake Version", (None, None)),
    ("C157355", (None, None)),
    (None, (None, None)),
])
def test_parse_version_label(label, expected):
    assert parse_version_label(label) == expected


def test_case_and_issue_labels_agree():
    assert parse_version_label("ParkSmart 2.2.001") == parse_version_label("PS 2.2.001")


def test_issue_labels_parse_to_stored_versions():
    for line in (DATA / "issues.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        raw = r.get("release_affected")
        if not raw or "," in raw:
            continue
        product, version = parse_version_label(raw)
        if version is not None and product == "PS":
            assert [version] == r["releases_affected"], r["ticket_key"]


def test_every_case_label_has_product_and_version():
    for line in (DATA / "cases.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        raw = c.get("release_raw") or c["release"]
        product, version = parse_version_label(raw)
        assert product and version, raw
