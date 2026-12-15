"""EnterpriseIQ Model Context Protocol (MCP) server.

Exposes an allowlisted set of EnterpriseIQ capabilities to MCP clients
(desktop assistants, IDEs, MCP Inspector, custom agents):

  - search_enterprise_knowledge   (read-only)
  - retrieve_document_sources     (read-only)
  - create_workflow_request       (creates a PENDING request only)
  - get_workflow_status           (read-only)

There is deliberately no approve/execute tool: approval happens through the
EnterpriseIQ API/UI by a named human, so an MCP client can never complete a
consequential action on its own.

Run (stdio):            python -m mcp_server.server
Run (streamable HTTP):  python -m mcp_server.server --http --port 8765
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Literal

# Allow `python mcp_server/server.py` as well as `python -m mcp_server.server`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402
from pydantic import Field  # noqa: E402
from typing_extensions import Annotated  # noqa: E402

from backend.knowledge_base import get_knowledge_base  # noqa: E402
from backend.workflows import REQUEST_TYPES, WorkflowCreate, WorkflowError, get_workflow_store  # noqa: E402

MCP_REQUESTER = os.getenv("MCP_REQUESTER", "mcp.client")

mcp = MCPServer(
    name="EnterpriseIQ",
    instructions=(
        "Enterprise knowledge tools. Search before answering policy questions and cite filenames. "
        "Workflow requests you create stay pending until a human approves them in EnterpriseIQ."
    ),
    version="2.0.0",
)

RequestType = Literal[tuple(REQUEST_TYPES)]  # type: ignore[valid-type]


@mcp.tool(annotations=ToolAnnotations(title="Search enterprise knowledge", readOnlyHint=True, openWorldHint=False))
def search_enterprise_knowledge(
    query: Annotated[str, Field(min_length=3, max_length=500, description="Natural-language question or keywords")],
    top_k: Annotated[int, Field(ge=1, le=10, description="Number of passages to return")] = 4,
) -> dict:
    """Search indexed enterprise documents and return the most relevant passages with sources."""
    hits = get_knowledge_base().retrieve(query, top_k=top_k)
    return {
        "query": query,
        "results": [
            {"citation": f"S{i}", **h.to_dict()} for i, h in enumerate(hits, start=1)
        ],
        "message": None if hits else "No passages met the relevance threshold.",
    }


@mcp.tool(annotations=ToolAnnotations(title="Retrieve document sources", readOnlyHint=True, openWorldHint=False))
def retrieve_document_sources(
    query: Annotated[str, Field(min_length=3, max_length=500)],
    filename: Annotated[str | None, Field(max_length=255, description="Optional: restrict to one file")] = None,
    top_k: Annotated[int, Field(ge=1, le=10)] = 3,
) -> dict:
    """List indexed documents and the source metadata (file, chunk, page, relevance) for matching passages."""
    kb = get_knowledge_base()
    hits = kb.retrieve(query, top_k=top_k, source=filename)
    return {
        "indexed_documents": kb.list_documents(),
        "sources": [
            {
                "citation": f"S{i}",
                "filename": h.source,
                "document_id": h.document_id,
                "chunk_index": h.chunk_index,
                "page": h.page,
                "relevance": round(h.relevance, 4),
                "excerpt": h.text[:300],
            }
            for i, h in enumerate(hits, start=1)
        ],
    }


@mcp.tool(
    annotations=ToolAnnotations(
        title="Create workflow request (requires human approval)",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )
)
def create_workflow_request(
    request_type: RequestType,
    details: Annotated[str, Field(min_length=10, max_length=2000)],
    priority: Literal["low", "normal", "high"] = "normal",
) -> dict:
    """Queue a workflow request for human approval. Nothing is executed until a person approves it."""
    record = get_workflow_store().create(
        WorkflowCreate(
            request_type=request_type,
            requester=MCP_REQUESTER,
            details=details,
            priority=priority,
            created_by="mcp",
        )
    )
    return {
        "request_id": record["request_id"],
        "status": record["status"],
        "requester": record["requester"],
        "message": "Pending human approval in EnterpriseIQ. It has not been executed.",
    }


@mcp.tool(annotations=ToolAnnotations(title="Get workflow status", readOnlyHint=True, openWorldHint=False))
def get_workflow_status(request_id: Annotated[str, Field(min_length=8, max_length=64)]) -> dict:
    """Return the current status of a workflow request."""
    try:
        r = get_workflow_store().get(request_id)
    except WorkflowError as exc:
        return {"request_id": request_id, "error": str(exc)}
    return {k: r[k] for k in ("request_id", "request_type", "status", "approver", "updated_at")}


def main() -> None:
    parser = argparse.ArgumentParser(description="EnterpriseIQ MCP server")
    parser.add_argument("--http", action="store_true", help="Serve streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        mcp.run("streamable-http", host=args.host, port=args.port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
