"""Shared fixtures. scope="session" = each PDF is parsed ONCE for the whole test run."""
import pytest
from pypdf import PdfReader

import config
from ingest import chunk, load_book


@pytest.fixture(scope="session")
def geron_reader():
    return PdfReader(config.BOOKS["ml_tensorflow"])


@pytest.fixture(scope="session")
def geron_pages():
    return load_book("ml_tensorflow")


@pytest.fixture(scope="session")
def geron_chunks(geron_pages):
    return chunk(geron_pages)
