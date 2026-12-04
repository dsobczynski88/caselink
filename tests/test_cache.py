import pytest

from rag.cache import AnswerCache, CacheMiss


def test_reuse_returns_newest(tmp_path):
    c = AnswerCache(tmp_path, "reuse")
    c.put("e", "answer", "v1.0.0", {"a": 1})
    c.put("e", "answer", "v1.0.0", {"a": 2})
    assert c.get("e", "answer", "v1.0.0") == {"a": 2}


def test_new_prompt_version_misses(tmp_path):
    c = AnswerCache(tmp_path, "reuse")
    c.put("e", "answer", "v1.0.0", {"a": 1})
    assert c.get("e", "answer", "v2.0.0") is None


def test_test_mode_raises_on_miss(tmp_path):
    with pytest.raises(CacheMiss):
        AnswerCache(tmp_path, "test").get("e", "answer", "v1.0.0")


def test_off_never_reads(tmp_path):
    AnswerCache(tmp_path, "reuse").put("e", "answer", "v1.0.0", {"a": 1})
    assert AnswerCache(tmp_path, "off").get("e", "answer", "v1.0.0") is None
