from langchain_ollama import OllamaEmbeddings
import config
from functools import lru_cache

class NomicEmbeddings(OllamaEmbeddings):

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        new_texts = []
        for text in texts:
            new_texts.append(f"search_document: {text}")
        return super().embed_documents(new_texts)

    def embed_query(self, text: str) -> list[float]:
        # NOT super().embed_query(): in OllamaEmbeddings it calls self.embed_documents(),
        # i.e. OUR override, which would add a 2nd prefix -> "search_document: search_query: ..."
        return super().embed_documents([f"search_query: {text}"])[0]



@lru_cache
def get_embeddings():
    return NomicEmbeddings(model=config.EMBED_MODEL, base_url=config.EMBED_BASE_URL)






