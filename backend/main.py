from uuid import uuid4
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from .core import KnowledgeBase, answer_question, submit_power_automate, create_dataverse_record

app = FastAPI(
    title="EnterpriseIQ API",
    description="Enterprise RAG knowledge assistant and workflow integration API.",
    version="1.0.0",
)
kb = KnowledgeBase()

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)

class WorkflowRequest(BaseModel):
    request_type: str = Field(min_length=2, max_length=120)
    requester: str = Field(min_length=2, max_length=120)
    details: str = Field(min_length=5, max_length=4000)

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "EnterpriseIQ", "indexed_chunks": kb.collection.count()}

@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")
        result = kb.ingest(file.filename or "uploaded_document", raw)
        return {"status": "indexed", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")

@app.post("/api/ask")
def ask(request: AskRequest):
    try:
        return answer_question(request.question, kb, request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}")

@app.post("/api/copilot/ask")
def copilot_ask(request: AskRequest):
    """Simple request/response contract for a Copilot Studio custom connector."""
    try:
        result = answer_question(request.question, kb, request.top_k)
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "provider": result["provider"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/workflows/submit")
def submit_workflow(request: WorkflowRequest):
    request_id = str(uuid4())
    payload = {
        "request_id": request_id,
        "request_type": request.request_type,
        "requester": request.requester,
        "details": request.details,
        "source": "EnterpriseIQ",
    }
    try:
        flow_result = submit_power_automate(payload)
        # Optional Dataverse mapping: adapt these logical column names to your table.
        dv_result = create_dataverse_record({
            "cr_name": request.request_type[:100],
            "cr_requester": request.requester,
            "cr_details": request.details,
            "cr_externalrequestid": request_id,
        })
        return {"request_id": request_id, "power_automate": flow_result, "dataverse": dv_result}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Workflow integration failed: {exc}")
