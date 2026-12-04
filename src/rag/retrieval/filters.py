import operator

from rag.versions import encode_version


def _in_range(field: str, code: int) -> dict:
    return {"$and": [{f"{field}_min": {"$lte": code}}, {f"{field}_max": {"$gte": code}}]}


def product_where(product: str) -> dict:
    return {"facility_code": {"$eq": product}}


def case_where(product: str, version: list[int]) -> dict:
    """Single source of truth for case -> ticket eligibility (Chroma `where` dialect).

    Ticket facility_code must equal the case product, and the case release must fall inside the ticket's
    affected range OR its reported range.
    """
    code = encode_version(version)
    return {"$and": [
        product_where(product),
        {"$or": [_in_range("releases_affected", code), _in_range("releases_reported", code)]},
    ]}


_OPS = {"$eq": operator.eq, "$ne": operator.ne, "$lt": operator.lt,
        "$lte": operator.le, "$gt": operator.gt, "$gte": operator.ge}


def matches_where(meta: dict, where: dict | None) -> bool:
    """Evaluate a Chroma `where` dict against one metadata dict. A missing key never matches (as in Chroma)."""
    if not where:
        return True
    ((key, cond),) = where.items()
    if key == "$and":
        return all(matches_where(meta, w) for w in cond)
    if key == "$or":
        return any(matches_where(meta, w) for w in cond)
    if key not in meta:
        return False
    ((op, value),) = cond.items() if isinstance(cond, dict) else (("$eq", cond),)
    return _OPS[op](meta[key], value)
