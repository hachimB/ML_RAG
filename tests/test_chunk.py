import pytest

import config

pytestmark = pytest.mark.slow

TITLE = config.BOOK_TITLES["ml_tensorflow"]


def split_header(text: str) -> tuple[str, str]:
    header, _, body = text.partition("\n")
    return header, body


def test_more_chunks_than_pages(geron_pages, geron_chunks):
    assert len(geron_chunks) > len(geron_pages)


def test_every_chunk_starts_with_a_context_header(geron_chunks):
    for c in geron_chunks:
        header, _ = split_header(c.page_content)
        assert header.startswith(f"[{TITLE} | ") and header.endswith("]")
        assert c.metadata["chapter"] in header


def test_header_has_no_empty_part(geron_chunks):
    # regression: pages without a section produced "... | ]"
    for c in geron_chunks:
        header, _ = split_header(c.page_content)
        assert "| ]" not in header and "|  |" not in header


def test_chunk_body_respects_chunk_size(geron_chunks):
    for c in geron_chunks:
        _, body = split_header(c.page_content)
        assert len(body) <= config.CHUNK_SIZE


def test_metadata_is_copied_to_chunks(geron_chunks):
    for c in geron_chunks:
        assert c.metadata["book"] == "ml_tensorflow"
        assert c.metadata["page"] >= 1
