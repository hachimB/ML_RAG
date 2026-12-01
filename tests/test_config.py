import config


def test_every_book_file_exists():
    missing = [book_id for book_id, path in config.BOOKS.items() if not path.exists()]
    assert not missing, f"PDF not found for: {missing}"


def test_every_book_has_a_display_title():
    # id (machine) and title (human) must stay in sync
    assert config.BOOKS.keys() == config.BOOK_TITLES.keys()


def test_chunk_overlap_smaller_than_chunk_size():
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE
