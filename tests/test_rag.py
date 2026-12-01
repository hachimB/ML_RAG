"""Pure parts of rag.py: no LLM, no database needed."""
import pytest

from langchain_core.documents import Document

import rag
from rag import EMPTY_QUESTION_MESSAGE, answer, condense_question, extract_citations, format_history, merge_round_robin


def test_condense_without_history_makes_no_llm_call(monkeypatch):
    def must_not_be_called():
        raise AssertionError("LLM called without history")
    monkeypatch.setattr(rag, "get_llm", must_not_be_called)
    assert condense_question("What is dropout?", []) == "What is dropout?"
    assert condense_question("What is dropout?", None) == "What is dropout?"


def test_condense_failure_falls_back_to_question(monkeypatch, caplog):
    def broken():
        raise RuntimeError("API down")
    monkeypatch.setattr(rag, "get_llm", broken)
    history = [{"role": "user", "content": "What is dropout?"}, {"role": "assistant", "content": "..."}]
    assert condense_question("And in PyTorch?", history) == "And in PyTorch?"
    assert "condense_question failed" in caplog.text          # degraded, but never silently


def test_format_history_keeps_last_messages_and_truncates():
    history = [{"role": "user", "content": f"q{i}"} for i in range(10)]
    history.append({"role": "assistant", "content": "x" * 2000})
    lines = format_history(history).splitlines()
    assert len(lines) == rag.HISTORY_MAX_MESSAGES
    assert lines[0].startswith("User: q5") and lines[-1].startswith("Assistant: ")
    assert len(lines[-1]) < rag.HISTORY_MAX_CHARS + 20


def d(text):
    return Document(page_content=text)


def test_round_robin_gives_every_query_its_best_chunk():
    # regression: the v2 merge filled 8 slots query by query -> query 3 never got in
    lists = [[d("a1"), d("a2"), d("a3")], [d("b1"), d("b2")], [d("c1")]]
    assert [x.page_content for x in merge_round_robin(lists, 4)] == ["a1", "b1", "c1", "a2"]


def test_round_robin_removes_duplicates():
    lists = [[d("x"), d("a")], [d("x"), d("b")]]
    assert [x.page_content for x in merge_round_robin(lists, 10)] == ["x", "a", "b"]


def test_round_robin_empty():
    assert merge_round_robin([], 8) == [] and merge_round_robin([[], []], 8) == []


@pytest.mark.parametrize("text, expected", [
    ("a [1] b [2]", {1, 2}),
    ("a [1, 4]", {1, 4}),             # regression: "[1, 4]" was ignored by r"\[(\d+)\]"
    ("a [1,4] and [4]", {1, 4}),
    ("no citation", set()),
    ("in 2020 [3]", {3}),             # a number outside brackets is not a citation
    ("see [a] or []", set()),         # brackets without numbers
])
def test_extract_citations(text, expected):
    assert extract_citations(text) == expected


@pytest.mark.parametrize("question", ["", "   ", None])
def test_empty_question_returns_early(question):
    # returns before retrieve()/LLM: works even with the DB and the LLM offline
    assert answer(question) == {"answer": EMPTY_QUESTION_MESSAGE, "sources": []}
