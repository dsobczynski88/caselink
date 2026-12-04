import re

# lower-cased label prefix -> product code (must equal the ticket's `facility_code`)
PRODUCT_PREFIXES = {
    "parksmart": "PS",
    "parksmart platform": "PS",
    "ps": "PS",
    "lotview dashboard": "LV",
    "lotview": "LV",
}
_LABEL = re.compile(r"^\s*(?P<product>.*?)\s*(?P<ver>\d+(?:\.\d+){1,2})\s*$")


def parse_version_label(label: str | None) -> tuple[str | None, list[int] | None]:
    """'ParkSmart Platform 2.1.100' -> ('PS', [2, 1, 100]); 'PS 2.2.001' -> ('PS', [2, 2, 1]).

    Returns (None, None) for labels without a number ('PS Future'); product is None if the prefix is unknown.
    """
    m = _LABEL.match(label or "")
    if not m:
        return None, None
    return PRODUCT_PREFIXES.get(m["product"].lower()), [int(p) for p in m["ver"].split(".")]


def encode_version(parts: list[int]) -> int:
    """[2, 0, 40] -> 2_000_040 (sortable; assumes minor/patch < 1000)."""
    major, minor, patch = (list(parts) + [0, 0, 0])[:3]
    return major * 1_000_000 + minor * 1_000 + patch


def version_meta(name: str, versions: list[list[int]] | None) -> dict[str, int]:
    """Collapse a list of releases into scalar <name>_min / <name>_max keys for Chroma filters.

    Example for releases_affected = [[2,0,40],[2,0,42],[2,1,3]]:
      {"releases_affected_min": 2000040, "releases_affected_max": 2001003}
    """
    if not versions:
        return {}
    encoded = [encode_version(v) for v in versions]
    return {f"{name}_min": min(encoded), f"{name}_max": max(encoded)}
