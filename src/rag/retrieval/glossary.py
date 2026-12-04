import re
from functools import lru_cache
from pathlib import Path

import yaml

GLOSSARY_PATH = Path(__file__).with_name("domain_glossary.yaml")
_BOUNDARY = r"(?<![A-Za-z0-9])(?:{})(?![A-Za-z0-9])"
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")  # keeps codes like 1.2.001 or rs485_checksum whole
STOPWORDS = frozenset({
    "the", "a", "an", "is", "was", "were", "be", "been", "of", "and", "or", "to", "in", "on", "at",
    "for", "with", "that", "this", "it", "as", "by", "from", "are", "has", "had", "have",
})  # deliberately keeps no / not / off / out: they matter in defect text


@lru_cache
def load_glossary(path: Path = GLOSSARY_PATH) -> dict[str, tuple[re.Pattern, ...]]:
    """canonical token -> compiled alias patterns (`expansion` in the YAML is not loaded yet)."""
    concepts = yaml.safe_load(path.read_text(encoding="utf-8"))["concepts"]
    return {
        c["canonical"]: tuple(
            re.compile(_BOUNDARY.format(a["pattern"]), 0 if a.get("case_sensitive") else re.IGNORECASE)
            for a in c["aliases"]
        )
        for c in concepts.values()
    }


def matched_concepts(text: str) -> list[str]:
    """Canonical tokens whose aliases match the original text; each concept is tested independently."""
    return [name for name, patterns in load_glossary().items() if any(p.search(text) for p in patterns)]


def bm25_tokens(text: str) -> list[str]:
    """Original tokens (lower-cased, stopwords dropped) plus one canonical token per matched concept."""
    canon = matched_concepts(text)  # matched before lowercasing: some aliases are case-sensitive
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
    return tokens + canon
