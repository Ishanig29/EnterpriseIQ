"""Allowlisted LangChain tools that the LLM can call.

Safety properties:
- Exactly three tools; there is no shell, file-system, HTTP or code-execution tool.
- Arguments are validated by Pydantic schemas before the tool body runs.
- ``create_workflow_request`` only creates a *pending* request. It cannot approve or
  dispatch anything; that needs a human decision through the API/UI.
- The requester identity comes from the authenticated caller, never from the model.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .knowledge_base import KnowledgeBase, RetrievedChunk
from .workflows import REQUEST_TYPES, WorkflowCreate, WorkflowStore


class SourceRegistry:
    """Gives each retrieved chunk a stable citation label (S1, S2, ...) across tool calls."""

    def __init__(self):
        self._by_key: dict[tuple[str, int], dict[str, Any]] = {}

    def register(self, chunk: RetrievedChunk) -> dict[str, Any]:
        key = (chunk.document_id, chunk.chunk_index)
        if key not in self._by_key:
            self._by_key[key] = {
                "citation": f"S{len(self._by_key) + 1}",
                "filename": chunk.source,
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "page": chunk.page,
                "relevance": round(chunk.relevance, 4),
                "excerpt": chunk.text[:400],
                "text": chunk.text,
            }
        return self._by_key[key]

    def all(self) -> list[dict[str, Any]]:
        return list(self._by_key.values())


class SearchArgs(BaseModel):
    query: str = Field(min_length=3, max_length=500, description="Natural-language search query.")
    top_k: int = Field(default=4, ge=1, le=8, description="How many passages to return.")


class SourcesArgs(BaseModel):
    query: str = Field(min_length=3, max_length=500, description="What the passages should be about.")
    filename: str | None = Field(default=None, max_length=255, description="Restrict to one indexed file.")
    top_k: int = Field(default=3, ge=1, le=8)


class WorkflowArgs(BaseModel):
    request_type: Literal[tuple(REQUEST_TYPES)] = Field(description="Category of the request.")  # type: ignore[valid-type]
    details: str = Field(min_length=10, max_length=2000, description="What the user needs, in plain language.")
    priority: Literal["low", "normal", "high"] = "normal"
    source_citations: list[str] = Field(
        default_factory=list, max_length=10, description="Citation labels (e.g. S1) that justify the request."
    )


def build_tools(
    kb: KnowledgeBase,
    store: WorkflowStore,
    requester: str,
    registry: SourceRegistry | None = None,
    created_by: Literal["agent", "mcp"] = "agent",
) -> tuple[list[StructuredTool], SourceRegistry]:
    registry = registry or SourceRegistry()

    def search_knowledge_base(query: str, top_k: int = 4) -> tuple[str, list[dict]]:
        hits = kb.retrieve(query, top_k=top_k)
        if not hits:
            return "No passages met the relevance threshold. The documents may not cover this.", []
        entries = [registry.register(h) for h in hits]
        text = "\n\n".join(f"[{e['citation']}] ({e['filename']}, chunk {e['chunk_index']})\n{e['text']}" for e in entries)
        return text, entries

    def retrieve_document_sources(query: str, filename: str | None = None, top_k: int = 3) -> tuple[str, list[dict]]:
        hits = kb.retrieve(query, top_k=top_k, source=filename)
        entries = [registry.register(h) for h in hits]
        summary = [
            {k: e[k] for k in ("citation", "filename", "document_id", "chunk_index", "page", "relevance", "excerpt")}
            for e in entries
        ]
        if not summary:
            return json.dumps({"sources": [], "message": "No matching passages."}), []
        return json.dumps({"sources": summary}), entries

    def create_workflow_request(
        request_type: str, details: str, priority: str = "normal", source_citations: list[str] | None = None
    ) -> tuple[str, dict]:
        known = {e["citation"] for e in registry.all()}
        cites = [c for c in (source_citations or []) if c in known]
        record = store.create(
            WorkflowCreate(
                request_type=request_type,
                requester=requester,
                details=details,
                priority=priority,
                source_citations=cites,
                created_by=created_by,
            )
        )
        msg = {
            "request_id": record["request_id"],
            "status": record["status"],
            "message": "Request created and waiting for human approval. It has NOT been executed.",
        }
        return json.dumps(msg), record

    common = dict(response_format="content_and_artifact", handle_validation_error=True, handle_tool_error=True)
    tools = [
        StructuredTool.from_function(
            func=search_knowledge_base,
            name="search_knowledge_base",
            description="Search the indexed enterprise documents (policies, procedures, SOPs). "
            "Use this before answering any question about company rules or processes.",
            args_schema=SearchArgs,
            **common,
        ),
        StructuredTool.from_function(
            func=retrieve_document_sources,
            name="retrieve_document_sources",
            description="Return source metadata (file, chunk, relevance, excerpt) for passages about a topic, "
            "optionally restricted to one filename. Use when the user asks where information comes from.",
            args_schema=SourcesArgs,
            **common,
        ),
        StructuredTool.from_function(
            func=create_workflow_request,
            name="create_workflow_request",
            description="Create a workflow request (e.g. leave exception, IT access) ONLY when the user explicitly "
            "asks to raise/submit/request something. The request is queued for human approval; it is not executed.",
            args_schema=WorkflowArgs,
            **common,
        ),
    ]
    return tools, registry
