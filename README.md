# EnterpriseIQ

An enterprise knowledge assistant that answers policy questions **only from indexed documents, with citations**. It lets an LLM **choose tools**, exposes the same capabilities through an **MCP server**, and routes follow-up actions through a **human-approval workflow** that can hand off to n8n.

Built with Python, FastAPI, Streamlit, LangChain, ChromaDB, the MCP Python SDK and n8n.

---

## Features

| Area | What it does |
|---|---|
| **LangChain RAG** | Custom LangChain loaders (PDF/DOCX/TXT/MD), `RecursiveCharacterTextSplitter`, `langchain-chroma` persistent store, LCEL chain (`prompt | model | parser`), `[S1]`-style citations |
| **Grounding** | Relevance threshold, "insufficient evidence" answers, citation validation, prompt-injection guard in the system prompt |
| **Providers** | Azure OpenAI and Ollama via `langchain-openai` / `langchain-ollama`; labelled extractive fallback when no LLM is configured |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` (default), Ollama, Azure OpenAI, or an offline hashing embedding (no download) |
| **Ingestion** | Filename + page + chunk metadata, duplicate detection by content hash, re-upload replaces old chunks, unsupported/empty file handling |
| **LLM tool calling** | `bind_tools` agent loop with 3 allowlisted, Pydantic-validated tools; tool results returned to the model as `ToolMessage`s; full call trace |
| **MCP server** | 4 tools (search, sources, create request, status) over stdio or streamable HTTP |
| **Workflows** | SQLite-backed requests: `pending_approval → approved → dispatched`; self-approval blocked; dispatch only after human approval |
| **n8n** | Importable workflow: webhook → validate → route for approval → record → structured response |
| **UI** | Streamlit dashboard: status, upload, RAG chat with citations, agent mode with tool trace, document browser, approval queue |

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit dashboard]
    MC[MCP client] -->|stdio / HTTP| MCP[MCP server]
    UI -->|REST| API[FastAPI]
    API --> RAG[LangChain RAG chain]
    API --> AG[Tool-calling agent]
    AG -->|bind_tools| LLM[(Azure OpenAI / Ollama)]
    RAG --> LLM
    AG --> T[Allowlisted tools]
    T --> KB
    MCP --> KB
    RAG --> KB[KnowledgeBase<br/>loaders + splitter]
    KB --> VS[(ChromaDB<br/>persistent)]
    T --> WF[(Workflow store<br/>SQLite)]
    MCP --> WF
    API -->|human approve| WF
    WF -->|approved only| N8N[n8n webhook]
    WF -.optional.-> PA[Power Automate / Dataverse]
```

## Tech stack

Python 3.11+, FastAPI, Streamlit, LangChain 1.x (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-openai`, `langchain-ollama`, `langchain-huggingface`), ChromaDB, sentence-transformers, MCP Python SDK 2.x, SQLite, n8n, pytest, Docker.

## Folder structure

```
backend/
  config.py          settings from .env
  loaders.py         LangChain document loaders (PDF/DOCX/TXT/MD)
  providers.py       chat-model + embedding adapters, offline hashing embeddings
  knowledge_base.py  splitting, Chroma storage, dedupe, retrieval
  rag.py             prompt templates, LCEL chain, citations, extractive fallback
  tools.py           allowlisted LangChain tools
  agent.py           model-driven tool-calling loop
  workflows.py       approval-gated workflow store + integrations
  main.py            FastAPI app
  core.py            backward-compatible helpers
mcp_server/server.py MCP server
frontend/app.py      Streamlit dashboard
integrations/
  n8n/enterpriseiq-approval-workflow.json
  mcp-client-config.example.json
  copilot-studio-openapi.yaml
sample_docs/         fictional leave, IT access, expense and shipment-exception docs
tests/               pytest suite (offline)
```

## Installation (Windows)

```powershell
git clone https://github.com/Ishanig29/EnterpriseIQ.git
cd EnterpriseIQ
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Run the API and UI in two terminals:

```powershell
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

Open http://localhost:8501 (UI) and http://localhost:8000/docs (Swagger). Upload the files in `sample_docs/`.

> First start downloads the MiniLM embedding model (~90 MB). To run fully offline, set `EMBEDDING_PROVIDER=hash` (lexical matching, lower quality).

## LLM configuration

With `LLM_PROVIDER=none` the app works without any API key: retrieval is real, and answers are clearly labelled **extractive** (relevant sentences + citations). Tool calling requires an LLM.

**Ollama (free, local)**

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text   # only if EMBEDDING_PROVIDER=ollama
```
```
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
```
Use a model that supports tool calling (llama3.1/3.2, qwen2.5, mistral-nemo).

**Azure OpenAI**
```
LLM_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_DEPLOYMENT=<chat deployment, e.g. gpt-4o-mini>
AZURE_OPENAI_API_VERSION=2024-10-21
```

## How the LangChain RAG pipeline works

1. **Load** — `loaders.py` implements `BaseLoader` subclasses returning `Document`s with `source`, `file_type` and (for PDFs) `page`.
2. **Split** — `RecursiveCharacterTextSplitter` (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `add_start_index=True`).
3. **Deduplicate** — SHA-256 of the file: identical content → `duplicate`; same filename with new content → old chunks removed (`replaced`).
4. **Embed & store** — `langchain_chroma.Chroma` with cosine distance, persisted to `CHROMA_PATH`.
5. **Retrieve** — `similarity_search_with_relevance_scores`, top-k, optional file filter, chunks under `MIN_RELEVANCE` dropped.
6. **Generate** — `ChatPromptTemplate | chat model | StrOutputParser`. The prompt numbers passages `[S1]..[Sn]`, requires citations, forbids invented details and treats passages as untrusted.
7. **Verify** — cited labels are parsed; citations that point to non-existent passages are reported in `invalid_citations`.
8. **No evidence** — empty index, nothing above threshold, or the model saying so → "I don't have enough information in the indexed documents".

## LLM tool calling

`backend/agent.py` binds three tools with `model.bind_tools(tools)`. The **model** decides which to call; the loop:

```
AIMessage.tool_calls → validate args (Pydantic) → run tool → ToolMessage → model … → final answer
```

| Tool | Purpose |
|---|---|
| `search_knowledge_base` | Passages with citation labels |
| `retrieve_document_sources` | Source metadata, optional per-file filter |
| `create_workflow_request` | Creates a **pending** request only |

Safeguards: no shell/file/HTTP/code tools; unknown tool names rejected; invalid arguments returned to the model as errors; iteration limit (`AGENT_MAX_ITERATIONS`); the requester identity comes from the API caller, not the model; citation labels are shared across calls so every source stays traceable. Without an LLM the endpoint returns `mode: tool_calling_unavailable` and the plain RAG result.

## MCP server

```powershell
python -m mcp_server.server                     # stdio
python -m mcp_server.server --http --port 8765  # streamable HTTP at /mcp
```

Tools: `search_enterprise_knowledge`, `retrieve_document_sources`, `create_workflow_request`, `get_workflow_status`. Read-only tools carry `readOnlyHint`. There is **no approve tool**, so an MCP client can only queue requests.

Client configuration (desktop MCP clients): see `integrations/mcp-client-config.example.json` and replace the paths. Debug with the MCP Inspector: `npx @modelcontextprotocol/inspector .venv\Scripts\python.exe mcp_server\server.py`.

## Workflow approval and n8n (optional)

1. A user, the agent or an MCP client creates a request → `pending_approval`.
2. A different person approves or rejects it (`POST /api/workflows/{id}/decision`, or the Workflows tab).
3. Only approved requests are sent to the configured integrations (`N8N_WEBHOOK_URL`, Power Automate, Dataverse).

**n8n setup**
1. Start n8n (`npx n8n` or Docker) → *Import from file* → `integrations/n8n/enterpriseiq-approval-workflow.json` → publish/activate it.
2. Set `N8N_WEBHOOK_URL=http://localhost:5678/webhook/enterpriseiq-workflow` in `.env` and restart the API.

The n8n workflow validates the payload, returns **400** for invalid or self-approved requests, **202 `approval_required`** with an approver group if there is no approval, and **200 `recorded`** (idempotent per `request_id`) for approved requests, recording them in workflow static data.

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness + chunk count |
| GET | `/api/status` | Provider, embedding, retrieval settings, counts, integrations |
| POST | `/api/ingest` | Upload a file (multipart `file`) → `indexed` / `replaced` / `duplicate` |
| GET | `/api/documents` | Indexed documents |
| DELETE | `/api/documents/{document_id}` | Remove a document's chunks |
| POST | `/api/search` | Retrieval only `{query, top_k, filename?}` |
| POST | `/api/ask` | RAG answer `{question, top_k, min_relevance?}` |
| POST | `/api/agent/ask` | Tool-calling agent `{question, requester}` |
| POST | `/api/copilot/ask` | Copilot Studio connector contract |
| GET | `/api/workflows/types` | Allowed request types |
| POST | `/api/workflows/submit` | Create a pending request |
| GET | `/api/workflows` | List (optional `?status=`) |
| GET | `/api/workflows/{id}` | Get one |
| POST | `/api/workflows/{id}/decision` | `{approver, decision: approve\|reject, comment}` |

## Testing

```powershell
python -m pytest -q
```

The suite (44 tests) runs fully offline: hashing embeddings, temporary Chroma/SQLite, no LLM keys. It covers loaders (incl. a generated PDF and DOCX), splitting, metadata, dedupe/replace, retrieval ranking on the sample docs, citations, insufficient evidence, the LCEL chain (scripted chat model), tool selection/validation/blocking/iteration limits (scripted model emitting real `tool_calls`), workflow validation and approval rules, all API endpoints, the MCP server (launched as a subprocess and called through the official MCP client) and Streamlit rendering (`streamlit.testing`).

## Docker

```powershell
copy .env.example .env
docker compose up --build
```
API on :8000, UI on :8501, data persisted in `./data`. For Ollama on the host, set `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

## Security considerations

- No authentication or authorization yet: run locally only. The approver name is self-declared.
- Secrets live in `.env` (git-ignored); never commit keys or Dataverse tokens.
- Retrieved text is treated as untrusted; the model is told to ignore instructions inside documents.
- The agent and MCP server have no code-execution, shell, file or arbitrary-HTTP tools.
- Consequential actions require a human approver who is not the requester.
- Uploads are limited by size (`MAX_UPLOAD_MB`) and type.

## Known limitations

- Answer quality with real LLMs depends on the model; smaller Ollama models may skip citations or tools.
- The `hash` embedding is lexical, not semantic; use MiniLM/Ollama/Azure embeddings for real use.
- Workflow approval has no identity verification; n8n records approvals in workflow static data, not a database.
- Scanned PDFs (images) are not OCR'd.
- Single-process SQLite store; not designed for horizontal scaling.

## Interview demo sequence

1. **Status** — show the sidebar: provider, embeddings, tool-calling availability.
2. **Ingest** — upload all four `sample_docs/`; re-upload one to show `duplicate`.
3. **RAG** — ask *"How many leave days can I carry forward and by when?"* → cited answer; open `[S1]` to show the passage.
4. **Grounding** — ask *"What is the parental leave policy?"* → insufficient evidence instead of an invented answer.
5. **Tool calling** (with Ollama/Azure) — *"Which document says how fast customs holds must be handled?"* → the trace shows `retrieve_document_sources`.
6. **Action** — *"Raise a leave exception to carry forward 8 days because of the Q1 project freeze"* → `create_workflow_request` → pending.
7. **Approval** — Workflows tab: try approving as the requester (blocked), then approve as a manager → dispatched to n8n → show the `recorded` response.
8. **MCP** — open the MCP Inspector, list the tools, run `search_enterprise_knowledge`.
9. **Tests** — `python -m pytest -q`.
