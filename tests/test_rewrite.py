"""Calls the company LLM: marked integration (run with: pytest -m integration)."""
import pytest

from rag import rewrite_queries

pytestmark = pytest.mark.integration


def test_rewrite_really_returns_queries():
    # regression: structured output silently failed -> [] -> v2 behaved exactly like v1
    queries = rewrite_queries("my loss becomes nan after a few epochs help??")
    assert 1 <= len(queries) <= 3
    assert all(isinstance(q, str) and q for q in queries)


def test_rewrite_translates_french_to_english():
    queries = rewrite_queries("Comment fonctionne le gradient boosting ?")
    assert any("boosting" in q.lower() for q in queries)
