from langchain_ollama import ChatOllama
import config
from functools import lru_cache


@lru_cache
def get_llm():
    return ChatOllama(
        model=config.OLLAMA_CLOUD_MODEL, 
        base_url=config.OLLAMA_BASE_URL, 
        temperature=0,
        client_kwargs={
        "headers": {
            "Authorization": f"Bearer {config.OLLAMA_API_KEY}"
            }
        }
    )
