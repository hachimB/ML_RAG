"""clean() is a pure function: fast tests, no PDF needed."""
import pytest

from ingest import clean


@pytest.mark.parametrize("raw, expected", [
    ("classifi-\ncation", "classification"),          # keyboard hyphen U+002D
    ("but‐\nler", "butler"),                       # typographic hyphen U+2010 (O'Reilly / Géron)
    ("optimiza-\n    tion", "optimization"),           # indented next line
])
def test_hyphenated_line_break_is_joined(raw, expected):
    assert clean(raw) == expected


def test_normal_hyphen_inside_a_line_is_kept():
    assert clean("state-of-the-art model") == "state-of-the-art model"


def test_repeated_spaces_and_tabs_collapse():
    assert clean("a    b\t\tc") == "a b c"


def test_three_or_more_newlines_become_two():
    assert clean("a\n\n\n\nb") == "a\n\nb"


def test_leading_and_trailing_whitespace_is_removed():
    assert clean("  \n hello \n ") == "hello"


def test_realistic_page():
    # your sample text from ingest.py, kept as a regression test
    text = """CHAPTER 1: INTRODUCTION TO MACHINE LEARNING
    Machine learn-
    ing is a field of artificial intelli-
    gence that enables computers to learn from data.



    Gradient descent is an optimiza-
    tion algorithm used to minimize a loss func-
    tion."""
    result = clean(text)
    for word in ("learning", "intelligence", "optimization", "function"):
        assert word in result
    assert "-\n" not in result
    assert "\n\n\n" not in result
    assert "  " not in result
