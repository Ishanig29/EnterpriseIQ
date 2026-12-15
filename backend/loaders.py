"""LangChain document loaders for the formats EnterpriseIQ accepts.

Each loader implements ``langchain_core.document_loaders.BaseLoader`` and yields
``Document`` objects with metadata (source filename, page, file type). They read
from in-memory bytes because uploads arrive over HTTP rather than from disk.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Iterator

from docx import Document as DocxDocument
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFormatError(ValueError):
    pass


class _BytesLoader(BaseLoader):
    file_type = "unknown"

    def __init__(self, filename: str, raw: bytes):
        self.filename = filename
        self.raw = raw

    def _meta(self, **extra) -> dict:
        return {"source": self.filename, "file_type": self.file_type, **extra}


class PDFBytesLoader(_BytesLoader):
    """One Document per PDF page so citations can point at a page number."""

    file_type = "pdf"

    def lazy_load(self) -> Iterator[Document]:
        reader = PdfReader(io.BytesIO(self.raw))
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                yield Document(page_content=text, metadata=self._meta(page=number))


class DocxBytesLoader(_BytesLoader):
    file_type = "docx"

    def lazy_load(self) -> Iterator[Document]:
        doc = DocxDocument(io.BytesIO(self.raw))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        yield Document(page_content="\n".join(parts), metadata=self._meta())


class TextBytesLoader(_BytesLoader):
    def __init__(self, filename: str, raw: bytes):
        super().__init__(filename, raw)
        self.file_type = Path(filename).suffix.lower().lstrip(".") or "txt"

    def lazy_load(self) -> Iterator[Document]:
        yield Document(page_content=self.raw.decode("utf-8", errors="replace"), metadata=self._meta())


def get_loader(filename: str, raw: bytes) -> BaseLoader:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return PDFBytesLoader(filename, raw)
    if suffix == ".docx":
        return DocxBytesLoader(filename, raw)
    if suffix in {".txt", ".md"}:
        return TextBytesLoader(filename, raw)
    raise UnsupportedFormatError(
        f"Unsupported file type '{suffix or 'none'}'. Supported formats: PDF, DOCX, TXT, MD"
    )


def load_documents(filename: str, raw: bytes) -> list[Document]:
    return get_loader(filename, raw).load()
