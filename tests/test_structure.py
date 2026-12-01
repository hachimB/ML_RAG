"""collect_marks + chapter_map on a real PDF. Expected values were checked by hand in the PDF viewer."""
import pytest

from ingest import chapter_map, collect_marks

pytestmark = pytest.mark.slow


def test_marks_are_sorted_by_page(geron_reader):
    pages = [page for page, _, _ in collect_marks(geron_reader)]
    assert pages == sorted(pages)


def test_marks_have_no_missing_page_and_max_depth_2(geron_reader):
    for page, level, title in collect_marks(geron_reader):
        assert page is not None
        assert 0 <= level <= 2
        assert title


def test_same_page_marks_keep_book_order(geron_reader):
    # 3 bookmarks on page 16: the LAST one in the book is "Machine Learning in Your Projects"
    # (bug fixed: sorting by title put "The Machine Learning Tsunami" last)
    assert chapter_map(geron_reader)[16] == ("Preface", "Machine Learning in Your Projects")


def test_part_level_is_skipped(geron_reader):
    # Géron nests chapters in "Part I/II": the chapter must not be "Part I..."
    assert chapter_map(geron_reader)[30][0] == "Chapter 1. The Machine Learning Landscape"


def test_deep_page_has_chapter_and_section(geron_reader):
    assert chapter_map(geron_reader)[579] == (
        "Chapter 16. Natural Language Processing with RNNs and Attention",
        "Attention Mechanisms",
    )


def test_every_page_has_an_entry(geron_reader):
    assert len(chapter_map(geron_reader)) == len(geron_reader.pages)
