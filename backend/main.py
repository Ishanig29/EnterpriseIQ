from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import config
from .agent import ToolCallingUnavailable, run_agent
from .knowledge_base import KnowledgeBase, get_knowledge_base
from .loaders import UnsupportedFormatError
from .providers import provider_status
from .rag import answer_question
from .workflows import (
    REQUEST_TYPES,
    WorkflowCreate,
    WorkflowDecision,
    WorkflowError,
    WorkflowStore,
    get_workflow_store,
)

app = FastAPI(
    title="EnterpriseIQ API",
    description="LangChain RAG knowledge assistant with LLM tool calling, MCP and approval-gated workflows.",
    version="2.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)
    min_relevance: float | None = Field(default=None, ge=0.0, le=1.0)


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    requester: str = Field(default="demo.user", min_length=2, max_length=120)


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)
    filename: str | None = None


@app.get("/api/health")
def health(kb: KnowledgeBase = Depends(get_knowledge_base)):
    return {"status": "ok", "service": "EnterpriseIQ", "indexed_chunks": kb.count()}


@app.get("/api/status")
def status(kb: KnowledgeBase = Depends(get_knowledge_base), store: WorkflowStore = Depends(get_workflow_store)):
    docs = kb.list_documents()
    return {
        **provider_status(),
        "indexed_documents": len(docs),
        "indexed_chunks": kb.count(),
        "pending_workflows": len(store.list(status="pending_approval")),
        "integrations": {
            "n8n": bool(config.N8N_WEBHOOK_URL),
            "power_automate": bool(config.POWER_AUTOMATE_WEBHOOK_URL),
            "dataverse": bool(config.DATAVERSE_URL and config.DATAVERSE_ACCESS_TOKEN),
        },
    }


@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...), kb: KnowledgeBase = Depends(get_knowledge_base)):
    raw = await file.read()
    if len(raw) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {config.MAX_UPLOAD_MB} MB limit.")
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return kb.ingest(file.filename or "uploaded_document.txt", raw)
    except (UnsupportedFormatError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")


@app.get("/api/documents")
def documents(kb: KnowledgeBase = Depends(get_knowledge_base)):
    return {"documents": kb.list_documents()}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, kb: KnowledgeBase = Depends(get_knowledge_base)):
    removed = kb.delete_document(document_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document_id": document_id, "chunks_removed": removed}


@app.post("/api/search")
def search(request: SearchRequest, kb: KnowledgeBase = Depends(get_knowledge_base)):
    hits = kb.retrieve(request.query, top_k=request.top_k, source=request.filename)
    return {"results": [h.to_dict() for h in hits]}


@app.post("/api/ask")
def ask(request: AskRequest, kb: KnowledgeBase = Depends(get_knowledge_base)):
    try:
        return answer_question(request.question, kb, request.top_k, request.min_relevance)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}")


@app.post("/api/agent/ask")
def agent_ask(
    request: AgentRequest,
    kb: KnowledgeBase = Depends(get_knowledge_base),
    store: WorkflowStore = Depends(get_workflow_store),
):
    try:
        return run_agent(request.question, kb, store, requester=request.requester)
    except ToolCallingUnavailable as exc:
        raise HTTPException(status_code=501, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent failed: {exc}")


@app.post("/api/copilot/ask")
def copilot_ask(request: AskRequest, kb: KnowledgeBase = Depends(get_knowledge_base)):
    """Simple request/response contract for a Copilot Studio custom connector."""
    try:
        result = answer_question(request.question, kb, request.top_k)
        return {"answer": result["answer"], "sources": result["sources"], "provider": result["provider"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/workflows/types")
def workflow_types():
    return {"request_types": REQUEST_TYPES}


@app.post("/api/workflows/submit", status_code=201)
def submit_workflow(request: WorkflowCreate, store: WorkflowStore = Depends(get_workflow_store)):
    """Create a workflow request. It waits in `pending_approval` until a human decides."""
    data = request.model_dump()
    data["created_by"] = "user"
    return store.create(WorkflowCreate(**data))


@app.get("/api/workflows")
def list_workflows(status: str | None = None, store: WorkflowStore = Depends(get_workflow_store)):
    return {"workflows": store.list(status=status)}


@app.get("/api/workflows/{request_id}")
def get_workflow(request_id: str, store: WorkflowStore = Depends(get_workflow_store)):
    try:
        return store.get(request_id)
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


@app.post("/api/workflows/{request_id}/decision")
def decide_workflow(request_id: str, decision: WorkflowDecision, store: WorkflowStore = Depends(get_workflow_store)):
    """Human approval gate. Only an approval triggers dispatch to n8n / Power Automate / Dataverse."""
    try:
        return store.decide(request_id, decision)
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
