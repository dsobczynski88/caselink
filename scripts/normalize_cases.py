"""Normalize test_data/cases.jsonl: add `product`, parsed `release`, keep the raw label. Idempotent.

Run from the repo root: python scripts/normalize_cases.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from rag.versions import parse_version_label  # noqa: E402

path = Path("test_data/cases.jsonl")
rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
for r in rows:
    raw = r.get("release_raw") or r["release"]  # second run: already normalized
    product, version = parse_version_label(raw)
    r.update(product=product, release=[version] if version else [], release_raw=raw)
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(f"normalized {len(rows)} cases")
