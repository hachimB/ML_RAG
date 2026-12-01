"""load_book on a real book. Expected values are FIXED (independent of config.SKIP_CHAPTERS)."""
import re

import pytest

pytestmark = pytest.mark.slow


def by_page(pages):
    return {d.metadata["page"]: d for d in pages}


@pytest.mark.parametrize("noise", ["Index", "Table of Contents", "Preface", "Copyright", "Colophon", ""])
def test_noise_chapters_are_removed(geron_pages, noise):
    assert not any(d.metadata["chapter"] == noise for d in geron_pages), f"'{noise}' pages must be removed"


def test_metadata_keys(geron_pages):
    expected = {"source", "book", "page", "page_label", "chapter", "section"}
    for d in geron_pages:
        assert set(d.metadata) == expected


def test_page_number_is_1_based_and_label_is_printed_page(geron_pages):
    page = by_page(geron_pages)[580]                    # what the PDF viewer shows
    assert page.metadata["page_label"] == "550"          # what is printed on the paper page
    assert page.metadata["chapter"].startswith("Chapter 16")


def test_every_page_has_a_label_and_a_chapter(geron_pages):
    assert all(d.metadata["page_label"] for d in geron_pages)
    assert all(d.metadata["chapter"] for d in geron_pages)


def test_no_tiny_pages(geron_pages):
    assert all(len(d.page_content) >= 150 for d in geron_pages)   # 200 before clean(), a bit less after


def test_no_hyphenated_line_break_left_in_real_book(geron_pages):
    # regression: 2,046 words like "but‐\nler" (U+2010) were left in Géron
    text = "\n".join(d.page_content for d in geron_pages)
    assert len(re.findall(r"\w[-‐]\s*\n\s*\w", text)) == 0
