"""Persistent vector knowledge base built on LangChain + ChromaDB."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .loaders import load_documents
from .providers import get_embeddings


def make_splitter(chunk_size: int | None = None, chunk_overlap: int | None = None) -> RecursiveCharacterTextSplitter:
    size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )


@dataclass
class RetrievedChunk:
    text: str
    source: str
    document_id: str
    chunk_index: int
    relevance: float
    page: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "page": self.page,
            "relevance": round(self.relevance, 4),
        }


class KnowledgeBase:
    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str | None = None,
        embeddings: Embeddings | None = None,
    ):
        self.embeddings = embeddings or get_embeddings()
        self.store = Chroma(
            collection_name=collection_name or config.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=persist_directory or config.CHROMA_PATH,
            collection_metadata={"hnsw:space": "cosine"},
            relevance_score_fn=lambda distance: 1.0 - distance,
        )

    # ------------------------------------------------------------------ ingest
    def count(self) -> int:
        return self.store._collection.count()

    def ingest(self, filename: str, raw: bytes) -> dict[str, Any]:
        """Load -> split -> embed -> store. Idempotent for identical content."""
        filename = filename or "uploaded_document"
        content_hash = hashlib.sha256(raw).hexdigest()[:16]

        existing = self.store.get(where={"content_hash": content_hash}, limit=1, include=["metadatas"])
        if existing["ids"]:
            meta = existing["metadatas"][0]
            return {
                "status": "duplicate",
                "document_id": meta.get("document_id", content_hash),
                "filename": meta.get("source", filename),
                "chunks_indexed": 0,
                "message": "Identical content is already indexed; nothing was added.",
            }

        docs = load_documents(filename, raw)
        chunks = make_splitter().split_documents(docs)
        chunks = [c for c in chunks if c.page_content.strip()]
        if not chunks:
            raise ValueError("No readable text found in the uploaded document.")

        replaced = self.delete_by_source(filename)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ids = []
        for i, chunk in enumerate(chunks):
            chunk.metadata.update(
                {
                    "document_id": content_hash,
                    "content_hash": content_hash,
                    "chunk_index": i,
                    "ingested_at": now,
                }
            )
            ids.append(f"{content_hash}-{i}")
        self.store.add_documents(chunks, ids=ids)
        return {
            "status": "replaced" if replaced else "indexed",
            "document_id": content_hash,
            "filename": filename,
            "chunks_indexed": len(chunks),
            "replaced_chunks": replaced,
        }

    def delete_by_source(self, filename: str) -> int:
        old = self.store.get(where={"source": filename}, include=[])
        if old["ids"]:
            self.store.delete(ids=old["ids"])
        return len(old["ids"])

    def delete_document(self, document_id: str) -> int:
        old = self.store.get(where={"document_id": document_id}, include=[])
        if old["ids"]:
            self.store.delete(ids=old["ids"])
        return len(old["ids"])

    def list_documents(self) -> list[dict[str, Any]]:
        data = self.store.get(include=["metadatas"])
        docs: dict[str, dict[str, Any]] = {}
        for meta in data["metadatas"]:
            doc_id = meta.get("document_id", "unknown")
            entry = docs.setdefault(
                doc_id,
                {
                    "document_id": doc_id,
                    "filename": meta.get("source", "unknown"),
                    "file_type": meta.get("file_type"),
                    "ingested_at": meta.get("ingested_at"),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["filename"])

    # --------------------------------------------------------------- retrieve
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_relevance: float | None = None,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0:
            return []
        k = min(top_k or config.TOP_K, total)
        threshold = config.MIN_RELEVANCE if min_relevance is None else min_relevance
        kwargs = {"filter": {"source": source}} if source else {}
        results = self.store.similarity_search_with_relevance_scores(query, k=k, **kwargs)
        hits = []
        for doc, score in results:
            if score < threshold:
                continue
            hits.append(_to_chunk(doc, score))
        return hits

    def as_retriever(self, top_k: int | None = None):
        """Standard LangChain retriever, for use in other LCEL chains."""
        return self.store.as_retriever(search_kwargs={"k": top_k or config.TOP_K})


def _to_chunk(doc: Document, score: float) -> RetrievedChunk:
    m = doc.metadata
    return RetrievedChunk(
        text=doc.page_content,
        source=m.get("source", "unknown"),
        document_id=m.get("document_id", ""),
        chunk_index=int(m.get("chunk_index", -1)),
        page=m.get("page"),
        relevance=float(score),
    )


_kb: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    """Lazily created singleton so importing the API does not load models."""
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb
