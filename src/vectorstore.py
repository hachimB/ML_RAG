from langchain_postgres import PGVector
import config
from embeddings import get_embeddings
from functools import lru_cache
from threading import Lock


_vectorstore_lock = Lock()


@lru_cache(maxsize=1)
def _create_store() -> PGVector:
    embeddings = get_embeddings()

    return PGVector(
        embeddings=embeddings,
        collection_name=config.COLLECTION,
        connection=config.PGVECTOR_CONNECTION_STRING,
        use_jsonb=True
    )


def get_vectorstore() -> PGVector:
    with _vectorstore_lock:
        return _create_store()