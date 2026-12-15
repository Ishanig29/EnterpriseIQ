import pytest
from fastapi.testclient import TestClient

from backend.knowledge_base import get_knowledge_base
from backend.main import app
from backend.workflows import get_workflow_store


@pytest.fixture
def client(kb, store):
    app.dependency_overrides[get_knowledge_base] = lambda: kb
    app.dependency_overrides[get_workflow_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def _upload(client, name, data):
    return client.post("/api/ingest", files={"file": (name, data, "text/plain")})


def test_status(client):
    body = client.get("/api/status").json()
    assert body["llm_provider"] == "none"
    assert body["embedding_provider"] == "hash"
    assert body["indexed_chunks"] == 0


def test_ingest_duplicate_and_unsupported(client):
    data = open("sample_docs/leave_policy.txt", "rb").read()
    r = _upload(client, "leave_policy.txt", data)
    assert r.status_code == 200 and r.json()["status"] == "indexed"
    assert _upload(client, "leave_policy.txt", data).json()["status"] == "duplicate"
    assert _upload(client, "evil.exe", b"MZ...").status_code == 400
    assert _upload(client, "empty.txt", b"").status_code == 400
    docs = client.get("/api/documents").json()["documents"]
    assert docs[0]["filename"] == "leave_policy.txt"


def test_ask_search_and_copilot(client):
    _upload(client, "leave_policy.txt", open("sample_docs/leave_policy.txt", "rb").read())
    r = client.post("/api/ask", json={"question": "How many leave days can be carried forward?", "top_k": 3})
    body = r.json()
    assert r.status_code == 200
    assert body["sources"][0]["filename"] == "leave_policy.txt"
    assert "5 unused" in body["answer"]
    assert client.post("/api/search", json={"query": "public holidays"}).json()["results"]
    assert client.post("/api/copilot/ask", json={"question": "carry forward leave"}).status_code == 200
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422


def test_agent_endpoint_without_llm_falls_back(client):
    _upload(client, "leave_policy.txt", open("sample_docs/leave_policy.txt", "rb").read())
    body = client.post("/api/agent/ask", json={"question": "How many leave days can be carried forward?"}).json()
    assert body["mode"] == "tool_calling_unavailable"


def test_workflow_lifecycle(client):
    r = client.post("/api/workflows/submit", json={
        "request_type": "IT access request", "requester": "arun.k", "details": "Need VPN access for remote work."})
    assert r.status_code == 201
    rid = r.json()["request_id"]
    assert r.json()["status"] == "pending_approval"
    assert client.get("/api/workflows", params={"status": "pending_approval"}).json()["workflows"][0]["request_id"] == rid
    assert client.post(f"/api/workflows/{rid}/decision", json={"approver": "arun.k", "decision": "approve"}).status_code == 403
    ok = client.post(f"/api/workflows/{rid}/decision", json={"approver": "it.manager", "decision": "approve"})
    assert ok.status_code == 200 and ok.json()["status"] == "dispatched"
    assert client.post(f"/api/workflows/{rid}/decision", json={"approver": "it.manager", "decision": "reject"}).status_code == 409
    assert client.get("/api/workflows/does-not-exist").status_code == 404
    bad = client.post("/api/workflows/submit", json={"request_type": "Delete DB", "requester": "x.y", "details": "please now"})
    assert bad.status_code == 422


def test_delete_document(client):
    doc_id = _upload(client, "leave_policy.txt", open("sample_docs/leave_policy.txt", "rb").read()).json()["document_id"]
    assert client.delete(f"/api/documents/{doc_id}").json()["chunks_removed"] > 0
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404
