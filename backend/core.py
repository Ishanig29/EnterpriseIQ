"""Backward-compatible helpers from the original EnterpriseIQ version.

The pipeline now lives in loaders.py / knowledge_base.py / rag.py; these wrappers keep
older imports (and the original tests) working.
"""
from __future__ import annotations

from .knowledge_base import KnowledgeBase, make_splitter  # noqa: F401
from .loaders import load_documents
from .rag import SYSTEM_PROMPT, answer_question  # noqa: F401


def extract_text(filename: str, raw: bytes) -> str:
    return "\n".join(d.page_content for d in load_documents(filename, raw))


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    if not text.strip():
        return []
    splitter = make_splitter(chunk_size, overlap)
    return [c for c in splitter.split_text(text) if c.strip()]
