# EnterpriseIQ — Enterprise Knowledge & Workflow Agent

EnterpriseIQ is a portfolio-grade reference application demonstrating **Retrieval-Augmented Generation (RAG), vector search, Azure OpenAI integration, Copilot Studio connectivity, and workflow automation**.

It answers questions from uploaded company documents with source citations, then optionally sends approved workflow requests to Microsoft Power Automate and Dataverse.

> Portfolio honesty: the local RAG path is implemented for development. Azure OpenAI, Power Automate, and Dataverse are optional integrations that require your own tenant, credentials, and configuration. Do not claim a cloud integration is deployed until you have tested it in your own environment.

## What it demonstrates

- Document ingestion: PDF, DOCX, and TXT
- Text chunking with overlap and metadata
- Vector embeddings and persistent ChromaDB storage
- Retrieval-augmented question answering with source references
- Azure OpenAI chat completion support
- Local Ollama support, with a clearly labelled extractive fallback
- FastAPI endpoints suitable for a Copilot Studio custom connector
- Power Automate webhook handoff for workflow requests
- Optional Dataverse row creation through the Dataverse Web API
- Streamlit user interface
- Basic input validation, health checks, and automated tests

## Architecture

```text
              ┌──────────────────────────────┐
              │       Streamlit UI           │
              │ Upload docs / Ask / Request  │
              └──────────────┬───────────────┘
                             │ HTTP
              ┌──────────────▼───────────────┐
              │          FastAPI             │
              │ /ingest  /ask  /workflow     │
              │ /copilot/ask  /health        │
              └──────┬───────────────┬───────┘
                     │               │
          ┌──────────▼──────┐  ┌─────▼────────────────┐
          │ RAG pipeline    │  │ Integration adapters │
          │ chunk → embed   │  │ Azure OpenAI         │
          │ Chroma → retrieve│ │ Power Automate       │
          │ cite sources    │  │ Dataverse            │
          └──────────┬──────┘  └──────────────────────┘
                     │
              ┌──────▼──────┐
              │ ChromaDB    │
              │ Vector DB   │
              └─────────────┘

Copilot Studio → Custom Connector / OpenAPI → FastAPI /copilot/ask
```

## Quick start (local)

Requirements: Python 3.10–3.12 recommended.

```bash
git clone https://github.com/Ishanig29/EnterpriseIQ.git
cd EnterpriseIQ

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux

uvicorn backend.main:app --reload
```

In a second terminal:

```bash
streamlit run frontend/app.py
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/api/health

On first run, the embedding model is downloaded by Sentence Transformers. The first start can take a few minutes.

## Configure an LLM

### Option A — Azure OpenAI (recommended for the EY-aligned cloud demonstration)

Set these in `.env`:

```env
LLM_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com/
AZURE_OPENAI_API_KEY=YOUR_KEY
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_DEPLOYMENT=YOUR_CHAT_DEPLOYMENT
```

The deployment name is the **model deployment name** in your Azure AI Foundry / Azure OpenAI resource, not necessarily the underlying model name.

### Option B — Ollama (local development)

Install Ollama and pull a model, for example:

```bash
ollama pull llama3.2
```

Then set:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

### Option C — no LLM configured

The application uses a transparent extractive fallback that returns relevant retrieved passages and their citations. This is useful for testing ingestion and retrieval, but it is **not generative AI**.

## Connect Power Automate

1. Create a Power Automate cloud flow with the **When an HTTP request is received** trigger.
2. Use a request body schema similar to:

```json
{
  "type": "object",
  "properties": {
    "request_id": {"type": "string"},
    "request_type": {"type": "string"},
    "requester": {"type": "string"},
    "details": {"type": "string"},
    "source": {"type": "string"}
  }
}
```

3. Add the actions you need (for example, post an approval card or create a task).
4. Copy the generated HTTP POST URL into `POWER_AUTOMATE_WEBHOOK_URL` in `.env`.
5. Restart the API and submit a workflow request from the UI.

Treat the webhook URL as a secret. Do not commit it to GitHub.

## Connect Dataverse

Create or identify a Dataverse table with columns that match your use case. Configure:

```env
DATAVERSE_URL=https://YOUR_ORG.crm.dynamics.com
DATAVERSE_ENTITY_SET=cr_requests
DATAVERSE_ACCESS_TOKEN=
```

The optional adapter expects a valid OAuth bearer token supplied by your secure runtime. For a production deployment, replace manual token configuration with Microsoft Entra ID application authentication / managed identity and least-privilege permissions. Never commit access tokens.

## Connect Copilot Studio

The API exposes `POST /api/copilot/ask`, designed as a simple action endpoint for a Copilot Studio custom connector.

1. Run the API in a reachable HTTPS environment (localhost is not reachable by a cloud-hosted Copilot Studio agent).
2. Import `integrations/copilot-studio-openapi.yaml` as a custom connector or use it as the basis for one.
3. Configure authentication appropriate to your environment. The sample is unauthenticated for local development only.
4. Add the connector action to a Copilot Studio topic or agent and map the user's question to `question`.
5. Map `answer` and `sources` into the agent's response.

For production, add Entra ID authentication, authorization, rate limiting, monitoring, and data-loss prevention controls before exposing business documents.

## API examples

Ingest a document:

```bash
curl -X POST http://localhost:8000/api/ingest \
  -F "file=@sample_docs/leave_policy.txt"
```

Ask a question:

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"How many annual leave days are provided?\",\"top_k\":4}"
```

Create a workflow request:

```bash
curl -X POST http://localhost:8000/api/workflows/submit \
  -H "Content-Type: application/json" \
  -d "{\"request_type\":\"HR policy clarification\",\"requester\":\"demo.user\",\"details\":\"Please ask HR to clarify the carry-forward rule.\"}"
```

## Suggested demo sequence

1. Start the API and UI.
2. Upload `sample_docs/leave_policy.txt`.
3. Ask: "How many annual leave days are provided, and what is the carry-forward limit?"
4. Show that the response contains source citations.
5. Ask a question that is not covered by the policy and demonstrate the "not enough evidence" behaviour.
6. Submit a workflow request. If Power Automate is configured, show the flow run; otherwise show the local integration status.
7. Explain how the Copilot Studio OpenAPI connector calls the same RAG endpoint.

## Repository structure

```text
EnterpriseIQ/
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── core.py
│   └── main.py
├── frontend/
│   └── app.py
├── integrations/
│   └── copilot-studio-openapi.yaml
├── sample_docs/
│   └── leave_policy.txt
├── tests/
│   ├── test_chunking.py
│   └── test_health.py
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Roadmap for a stronger v2

- Microsoft Entra ID authentication and role-based access control
- Azure AI Search vector index as a managed vector-store option
- Document-level access filters
- Evaluation dataset with answer faithfulness / retrieval precision metrics
- Human approval and audit trail for sensitive workflows
- Dataverse managed identity integration
- CI pipeline and deployment to Azure App Service

## Security notes

This is a learning/portfolio starter, not a production-ready enterprise system. It does not implement user authentication, document-level authorization, secrets vaulting, or comprehensive prompt-injection protection. Use synthetic documents only until those controls are implemented and reviewed.
