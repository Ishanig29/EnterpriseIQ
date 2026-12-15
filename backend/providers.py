"""LangChain adapters for chat models and embeddings.

Chat: Azure OpenAI (langchain-openai) or Ollama (langchain-ollama); ``None`` when no
provider is configured, which switches the app to its labelled extractive fallback.

Embeddings: HuggingFace sentence-transformers (default), Ollama, Azure OpenAI, or a
local hashing embedding that needs no model download (offline demos and tests).
"""
from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from . import config

_STOPWORDS = set(
    "a an and are as at be by can do does for from has have how i in is it its may me must my "
    "of on or our should so that the their them there these this to was we what when where which "
    "who will with you your company employee employees many much get policy".split()
)


def _tokens(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]
    # light stemming so "days"/"day" and "requests"/"request" match
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


class HashingEmbeddings(Embeddings):
    """Deterministic lexical embeddings (feature hashing of words and word bigrams).

    This is *not* a semantic model: it matches shared vocabulary, not meaning. It exists
    so the full LangChain/Chroma pipeline runs with no network access or GPU.
    """

    def __init__(self, dimensions: int = 1024):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        toks = _tokens(text)
        features = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for feat in features:
            digest = hashlib.md5(feat.encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[0] = 1e-6  # Chroma rejects all-zero vectors
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings() -> Embeddings:
    provider = config.EMBEDDING_PROVIDER
    if provider == "hash":
        return HashingEmbeddings()
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=config.OLLAMA_EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)
    if provider == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        if not config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT:
            raise RuntimeError("EMBEDDING_PROVIDER=azure needs AZURE_OPENAI_EMBEDDING_DEPLOYMENT.")
        return AzureOpenAIEmbeddings(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
            azure_deployment=config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        )
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    raise RuntimeError(f"Unknown EMBEDDING_PROVIDER '{provider}'.")


def get_chat_model() -> BaseChatModel | None:
    provider = config.LLM_PROVIDER
    if provider == "azure":
        missing = [
            name
            for name, value in {
                "AZURE_OPENAI_ENDPOINT": config.AZURE_OPENAI_ENDPOINT,
                "AZURE_OPENAI_API_KEY": config.AZURE_OPENAI_API_KEY,
                "AZURE_OPENAI_DEPLOYMENT": config.AZURE_OPENAI_DEPLOYMENT,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(f"Azure OpenAI selected but missing: {', '.join(missing)}")
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
            azure_deployment=config.AZURE_OPENAI_DEPLOYMENT,
            temperature=config.LLM_TEMPERATURE,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=config.LLM_TEMPERATURE
        )
    return None


def provider_status() -> dict:
    llm = config.LLM_PROVIDER
    configured = llm in {"azure", "ollama"}
    if llm == "azure":
        configured = all([config.AZURE_OPENAI_ENDPOINT, config.AZURE_OPENAI_API_KEY, config.AZURE_OPENAI_DEPLOYMENT])
    model = {
        "azure": config.AZURE_OPENAI_DEPLOYMENT or None,
        "ollama": config.OLLAMA_MODEL,
    }.get(llm)
    return {
        "llm_provider": llm,
        "llm_model": model,
        "llm_configured": configured,
        "tool_calling_available": configured,
        "embedding_provider": config.EMBEDDING_PROVIDER,
        "embedding_model": {
            "huggingface": config.EMBEDDING_MODEL,
            "ollama": config.OLLAMA_EMBEDDING_MODEL,
            "azure": config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT or None,
            "hash": "hashing-1024 (lexical, offline)",
        }.get(config.EMBEDDING_PROVIDER),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "min_relevance": config.MIN_RELEVANCE,
    }
