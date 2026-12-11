# EnterpriseIQ — Enterprise Knowledge & Workflow Agent

A portfolio reference implementation for enterprise document intelligence, RAG-based Q&A, API-first workflows, and Microsoft ecosystem integration patterns.

> **Status and limitations:** This is an educational/reference implementation, not a production deployment. Local API/UI components are scaffolded. Azure OpenAI, Power Automate, Dataverse, and Copilot Studio integrations require tenant credentials/configuration and have not been validated against live services. Python syntax validation passed during packaging, but the full test suite and live integrations have not been run here.

## Features

- PDF, DOCX, TXT, and Markdown document extraction
- Text chunking with overlap and source metadata
- Retrieval and extractive fallback answering
- FastAPI endpoints for health, ingestion, Q&A, Copilot-facing Q&A, and workflow submission
- Streamlit interface for document upload, asking questions, and submitting workflow requests
- Azure OpenAI/Ollama configuration points
- Sample Copilot Studio OpenAPI definition
- Optional Power Automate and Dataverse integration configuration points

## Stack

Python · FastAPI · Streamlit · ChromaDB · Sentence Transformers · Azure OpenAI · Ollama · Docker · Pytest

## Repository layout

```
backend/        API, settings, document utilities
frontend/       Streamlit UI
integrations/   Copilot Studio OpenAPI starter
sample_docs/    Fictional sample policy
tests/          Basic API and chunking tests
```

## Run locally

Use Python 3.11 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Do not commit secrets.

Start the API:

```bash
uvicorn backend.main:app --reload --port 8000
```

Start the UI in another terminal:

```bash
streamlit run frontend/app.py
```

API docs: http://localhost:8000/docs

Docker Compose is also provided:

```bash
docker compose up --build
```

## API routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/ingest` | Upload and index documents |
| POST | `/api/ask` | Ask questions against indexed content |
| POST | `/api/copilot/ask` | Copilot-facing question endpoint |
| POST | `/api/workflows/submit` | Submit a demo workflow request |

## Microsoft integration notes

The repository contains starter patterns, not a deployed tenant integration. To connect Microsoft services, configure tenant-specific authentication, API URLs, permissions, DLP policies, and environment variables. Refer to `integrations/copilot-studio-openapi.yaml`.

## Validation

```bash
python -m compileall -q backend frontend tests
pytest -q
```

Only syntax validation was completed during packaging. Run the test suite in your environment and verify each integration using your own credentials.

## Security notes

- Never commit `.env`, API keys, or access tokens.
- Do not upload confidential or regulated business data to an unsecured demo.
- Add authentication, authorization, tenant isolation, audit logs, rate limits, and retention controls before production use.
- Treat retrieved documents as untrusted input; apply prompt-injection defenses and approval gates for workflow actions.

## Author

**Ishani Goswami** — AI/ML and software engineering portfolio project.
