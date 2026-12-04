import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document

from ..versions import version_meta

logger = logging.getLogger(__name__)

TEXT_FIELDS = ("headline", "details", "actions_taken", "observed_result", "expected_result",
               "setup_notes", "workaround")

META_FIELDS = ("ticket_key", "facility_code", "ticket_type", "status", "origin", "created", "updated",
               "found_in_stage", "labels")

VERSION_FIELDS = ("releases_affected", "releases_fixed", "releases_reported")


def validation_gate(row: dict, patterns: list[re.Pattern], key: str) -> dict[str, str]:
    """Return only the TEXT_FIELDS holding real content; log each boilerplate field that is dropped."""
    kept: dict[str, str] = {}
    for field in TEXT_FIELDS:
        text = str(row.get(field) or "").strip()
        if not text:
            continue
        if any(p.match(text) for p in patterns):
            logger.info("validation_gate: dropped %s.%s (boilerplate: %r)", key, field, text)
            continue
        kept[field] = text
    return kept


def row_to_parents(row: dict, source: str, row_idx: int, patterns: list[re.Pattern]) -> list[Document]:
    """One parent Document per surviving TEXT_FIELD; every parent carries the ticket's metadata.

    parent_id is "<ticket_key>__<field>" ("__" because LocalFileStore keys become filenames, and ":" is invalid on Windows).
    """
    key = row.get("ticket_key") or f"{Path(source).stem}-{row_idx}"
    sections = validation_gate(row, patterns, key)
    if not sections:
        logger.warning("No usable sections left for %s (row %d in %s)", key, row_idx, source)
        return []

    meta = {f: row[f] for f in META_FIELDS if row.get(f) is not None}
    if isinstance(meta.get("labels"), list):  # Chroma metadata must be scalar
        meta["labels"] = ", ".join(map(str, meta["labels"]))
    for name in VERSION_FIELDS:
        meta.update(version_meta(name, row.get(name)))

    header = f"[{key}] {str(row.get('headline') or '').strip()}"
    return [
        Document(
            page_content=f"{header}\n## {field}\n{text}",
            metadata={**meta, "source": source, "row": row_idx, "ticket_key": key,
                      "doc_id": key, "section": field, "parent_id": f"{key}__{field}"},
        )
        for field, text in sections.items()
    ]


def load_parents(raw_dir: Path, boilerplate_patterns: list[str], glob: str = "*.jsonl") -> Iterator[Document]:
    """Load every file under raw_dir matching `glob` as section-level parent Documents (boilerplate fields removed)."""
    patterns = [re.compile(p, re.I) for p in boilerplate_patterns]
    for path in sorted(raw_dir.rglob(glob)):
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    yield from row_to_parents(json.loads(line), str(path), i, patterns)
