"""Starts the MCP server as a subprocess and talks to it over stdio with the official MCP client."""
import json
import os
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def server_env(tmp_path):
    env = {
        **os.environ,
        "EMBEDDING_PROVIDER": "hash",
        "CHROMA_PATH": str(tmp_path / "chroma"),
        "WORKFLOW_DB_PATH": str(tmp_path / "wf.db"),
        "COLLECTION_NAME": "mcp_test",
        "MCP_REQUESTER": "mcp.tester",
    }
    # Seed the knowledge base the server will open.
    from backend.knowledge_base import KnowledgeBase
    from backend.providers import HashingEmbeddings

    kb = KnowledgeBase(str(tmp_path / "chroma"), "mcp_test", HashingEmbeddings())
    kb.ingest("leave_policy.txt", (ROOT / "sample_docs" / "leave_policy.txt").read_bytes())
    return env


def _run(env, fn):
    async def main():
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], env=env, cwd=str(ROOT))
        async with Client(params) as client:
            return await fn(client)

    return anyio.run(main)


def _json(result):
    return json.loads(result.content[0].text)


def test_tool_definitions(server_env):
    async def fn(c):
        return (await c.list_tools()).tools

    tools = {t.name: t for t in _run(server_env, fn)}
    assert set(tools) == {"search_enterprise_knowledge", "retrieve_document_sources",
                          "create_workflow_request", "get_workflow_status"}
    assert tools["search_enterprise_knowledge"].annotations.read_only_hint is True
    assert tools["create_workflow_request"].annotations.read_only_hint is False
    schema = tools["create_workflow_request"].input_schema
    assert "Leave exception" in json.dumps(schema)
    assert set(schema["required"]) >= {"request_type", "details"}


def test_tool_invocation_and_approval_safeguard(server_env):
    async def fn(c):
        search = _json(await c.call_tool("search_enterprise_knowledge", {"query": "carry forward annual leave"}))
        sources = _json(await c.call_tool("retrieve_document_sources", {"query": "public holidays"}))
        created = _json(await c.call_tool("create_workflow_request", {
            "request_type": "Leave exception", "details": "Carry forward 8 days due to project freeze."}))
        status = _json(await c.call_tool("get_workflow_status", {"request_id": created["request_id"]}))
        bad = await c.call_tool("create_workflow_request", {"request_type": "Run shell", "details": "rm -rf /tmp/x"})
        return search, sources, created, status, bad

    search, sources, created, status, bad = _run(server_env, fn)
    assert search["results"][0]["source"] == "leave_policy.txt"
    assert sources["indexed_documents"][0]["filename"] == "leave_policy.txt"
    assert created["status"] == "pending_approval" and created["requester"] == "mcp.tester"
    assert status["status"] == "pending_approval" and status["approver"] is None
    assert bad.is_error is True
