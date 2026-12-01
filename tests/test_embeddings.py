"""Needs the local Ollama server. Skipped automatically if it is not running."""
import numpy as np
import pytest
import requests
from langchain_ollama import OllamaEmbeddings

import config
from embeddings import get_embeddings


def ollama_is_up() -> bool:
    try:
        return requests.get(f"{config.EMBED_BASE_URL}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ollama_is_up(), reason="local Ollama not running"),
]


@pytest.fixture(scope="module")
def emb():
    return get_embeddings()


@pytest.fixture(scope="module")
def plain():
    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.EMBED_BASE_URL)


def test_document_prefix_is_applied(emb, plain):
    assert np.allclose(emb.embed_documents(["hello"])[0],
                       plain.embed_documents(["search_document: hello"])[0])


def test_query_prefix_is_applied(emb, plain):
    assert np.allclose(emb.embed_query("hello"), plain.embed_query("search_query: hello"))


def test_vector_size(emb):
    assert len(emb.embed_query("hello")) == 768


def test_relevant_document_scores_higher(emb):
    q = np.array(emb.embed_query("What is gradient descent?"))
    docs = np.array(emb.embed_documents([
        "Gradient descent updates parameters in the opposite direction of the gradient of the loss.",
        "Boil the pasta in salted water for ten minutes, then drain it.",
    ]))
    scores = docs @ q / (np.linalg.norm(docs, axis=1) * np.linalg.norm(q))
    assert scores[0] > scores[1]
