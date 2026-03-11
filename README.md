# AI Gateway

A production-ready AI Gateway that runs alongside a Mattermost instance.  
It **automatically routes** user requests to either a **local private LLM** (Ollama) for
company-sensitive queries or an **external LLM** (OpenAI / Anthropic) for general knowledge.

---

## Architecture

```
User → Mattermost → Mattermost Plugin
                          │
                          ▼
                   AI Gateway API  (FastAPI, port 8000)
                          │
              ┌───────────▼───────────┐
              │     API Middleware    │
              │  (Auth · Logging)     │
              └───────────┬───────────┘
                          │
              ┌───────────▼───────────┐
              │   Intent Classifier   │
              │  (rule-based + LLM)   │
              └──────┬────────┬───────┘
                     │ internal│ external
           ┌─────────▼─┐    ┌──▼────────────┐
           │  LOCAL LLM │    │  EXTERNAL LLM │
           │  (Ollama)  │    │  OpenAI /     │
           │            │    │  Anthropic    │
           └──────┬─────┘    └──────┬────────┘
                  │                 │
       ┌──────────▼──────────┐      │ (content filter runs
       │ LLM Orchestrator    │      │  before this path)
       │  · RAG retrieval    │      │
       │  · Tool-call loop   │      │
       └──────┬──────────────┘      │
              │                     │
   ┌──────────▼──────────┐          │
   │  Retrieval Layer    │          │
   │  · Qdrant (vector)  │          │
   │  · Swagger index    │          │
   │  · Docs index       │          │
   └──────────┬──────────┘          │
              │                     │
   ┌──────────▼──────────┐          │
   │    Tool Layer       │          │
   │  · jira_search      │          │
   │  · jira_get_ticket  │          │
   │  · swagger_search   │          │
   └─────────────────────┘          │
                                    │
              └──────────────────── ▼
                            Response to Mattermost
```

---

## Project Structure

```
ai-gateway/
├── app/
│   ├── main.py                   # FastAPI entry point
│   ├── config.py                 # Settings (pydantic-settings)
│   ├── api/
│   │   ├── middleware/
│   │   │   ├── auth.py           # Bearer token enforcement
│   │   │   └── logging.py        # Structured request logging
│   │   └── routes/
│   │       ├── chat.py           # POST /chat
│   │       ├── ingest.py         # POST /ingest/swagger, /ingest/document
│   │       └── health.py         # GET /health
│   ├── router/
│   │   └── intent_classifier.py  # Two-stage routing (rules + LLM)
│   ├── retrieval/
│   │   ├── vector_store.py       # Qdrant abstraction
│   │   ├── embeddings.py         # Ollama embedding client
│   │   ├── swagger_indexer.py    # OpenAPI → vector store
│   │   └── retriever.py          # RAG retrieval & formatting
│   ├── tools/
│   │   ├── base.py               # BaseTool + ToolRegistry
│   │   ├── jira_tool.py          # Jira API tools (4 tools)
│   │   └── swagger_tool.py       # Swagger semantic search tool
│   ├── llm/
│   │   ├── base.py               # BaseLLMClient interface
│   │   ├── local_llm.py          # Ollama client
│   │   ├── external_llm.py       # OpenAI + Anthropic clients
│   │   └── orchestrator.py       # ReAct loop + prompt building
│   ├── security/
│   │   └── content_filter.py     # Regex-based PII/secret filter
│   └── observability/
│       ├── logger.py             # structlog JSON logger
│       └── metrics.py            # Prometheus counters/histograms
├── scripts/
│   └── ingest_swagger.py         # CLI: bulk-ingest OpenAPI specs
├── tests/
│   ├── test_router.py
│   ├── test_retrieval.py
│   └── test_tools.py
├── prompts/
│   └── prompts.py                # Reference prompt templates
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── prometheus.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Prerequisites

| Requirement             | Version | Notes                            |
| ----------------------- | ------- | -------------------------------- |
| Python                  | ≥ 3.11  |                                  |
| Docker + Docker Compose | Latest  | For the full stack               |
| Ollama                  | Latest  | [ollama.com](https://ollama.com) |
| Qdrant                  | v1.9+   | Runs in Docker                   |

---

## Quick Start (Local Development)

### 1. Clone and configure

```bash
cd ai-gateway
cp .env.example .env
# Edit .env and fill in at minimum: API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY
```

### 2. Install Ollama and pull models

```bash
# Install Ollama (Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Pull the required models
ollama pull llama3
ollama pull nomic-embed-text
```

### 3. Start Qdrant

```bash
docker run -d -p 6333:6333 -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant:v1.9.2
```

### 4. Create virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5. Start the gateway

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API docs.

---

## Full Stack with Docker Compose

```bash
# Copy and configure .env
cp .env.example .env

# Build and start everything (gateway + qdrant + ollama + prometheus)
cd docker
docker compose up --build

# First run: model-puller will automatically pull llama3 and nomic-embed-text
# This may take several minutes depending on your connection speed.
```

---

## API Reference

### Authentication

All endpoints (except `/health`) require:

```
Authorization: Bearer <API_KEY>
```

---

### POST /chat

Send a message and get an AI response.

**Request:**

```json
{
  "user": "john.doe",
  "message": "What are the open bugs in the BACKEND project?",
  "context": {
    "channel": "engineering",
    "mattermost_user_id": "abc123"
  }
}
```

**Response:**

```json
{
  "answer": "Here are the open bugs in the BACKEND project:\n\n- **BACKEND-142** – Login fails on Safari (Priority: High)\n- **BACKEND-138** – Rate limiter not applied to /export endpoint (Priority: Medium)\n...",
  "source": "local_llm",
  "tools_used": ["jira_get_project_bugs"],
  "route_reason": "Internal keywords detected: jira, bug"
}
```

---

### POST /ingest/swagger

Index an OpenAPI specification into the vector store.

```bash
curl -X POST http://localhost:8000/ingest/swagger \
  -H "Authorization: Bearer your-api-key" \
  -F "file=@openapi.yaml" \
  -F "service_name=user-service"
```

**Response:**

```json
{
  "status": "ok",
  "indexed_chunks": 47,
  "collection": "swagger_endpoints"
}
```

---

### POST /ingest/document

Index a plain-text or Markdown document.

```bash
curl -X POST http://localhost:8000/ingest/document \
  -H "Authorization: Bearer your-api-key" \
  -F "file=@architecture.md" \
  -F "source_name=Architecture ADR-001"
```

---

### GET /health

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"1.0.0","app":"AI Gateway"}
```

---

### GET /metrics

Prometheus metrics endpoint.

---

## Ingesting Swagger Specs (CLI)

```bash
# Single file
python scripts/ingest_swagger.py \
  --file services/user-service/openapi.yaml \
  --service user-service \
  --gateway-url http://localhost:8000 \
  --api-key your-api-key

# Entire directory
python scripts/ingest_swagger.py \
  --dir services/ \
  --gateway-url http://localhost:8000 \
  --api-key your-api-key
```

---

## Routing Logic

| Message contains             | Routed to         |
| ---------------------------- | ----------------- |
| jira, ticket, bug, sprint    | Local LLM         |
| api, swagger, endpoint       | Local LLM         |
| architecture, internal, our  | Local LLM         |
| deploy, kubernetes, pipeline | Local LLM         |
| Ambiguous → LLM classifier   | Local or External |
| General knowledge            | External LLM      |

The classifier uses a **two-stage** approach:

1. **Keyword rules** – instant decision for clear-cut messages (confidence ≥ 0.9)
2. **Local LLM classifier** – for ambiguous messages (asks `llama3` to classify)

---

## Security

- **API key** on every request (Bearer token)
- **Content filter** runs before every external LLM call – regex patterns detect passwords, API keys, JWTs, internal IPs
- If the content filter blocks a message destined for an external LLM, it is **automatically re-routed to the local LLM** instead of being rejected
- The local LLM and Qdrant run fully on-premise; **private data never leaves the server**

---

## Available Tools

| Tool                        | Description                            |
| --------------------------- | -------------------------------------- |
| `jira_search_tickets`       | Full-text / JQL search across tickets  |
| `jira_get_ticket`           | Fetch full details of a ticket by key  |
| `jira_get_project_bugs`     | All open bugs for a given project      |
| `jira_get_assigned_tickets` | Tickets assigned to a user             |
| `swagger_search_endpoints`  | Semantic search over indexed API specs |

### Adding a New Tool

1. Create `app/tools/my_tool.py`
2. Subclass `BaseTool`, implement `run()`
3. Import the module in `app/llm/orchestrator.py`

```python
# app/tools/github_tool.py
from app.tools.base import BaseTool, ToolParameter, tool_registry

class GitHubSearchTool(BaseTool):
    name = "github_search_code"
    description = "Search code in the company GitHub organization"
    parameters = [ToolParameter("query", "Code search query")]

    async def run(self, query: str):
        # ... call GitHub API ...
        return {"results": [...]}

tool_registry.register(GitHubSearchTool())
```

---

## Running Tests

```bash
source .venv/bin/activate
pytest -v
```

---

## Observability

| Signal               | Where                                                                                                                              |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Structured JSON logs | stdout (pipe to Loki, Datadog, etc.)                                                                                               |
| Prometheus metrics   | `GET /metrics`                                                                                                                     |
| Key metrics          | `ai_gateway_requests_total`, `ai_gateway_llm_latency_seconds`, `ai_gateway_routing_decisions_total`, `ai_gateway_tool_calls_total` |

---

## Configuration Reference

See [.env.example](.env.example) for the full list of environment variables.

| Variable                      | Default            | Description                         |
| ----------------------------- | ------------------ | ----------------------------------- |
| `API_KEY`                     | `change-me`        | Shared secret for Mattermost plugin |
| `OLLAMA_MODEL`                | `llama3`           | Local model to use                  |
| `EMBEDDING_MODEL`             | `nomic-embed-text` | Embedding model (Ollama)            |
| `PREFERRED_EXTERNAL_PROVIDER` | `openai`           | `openai` or `anthropic`             |
| `JIRA_BASE_URL`               | –                  | Your Jira instance URL              |
| `ENABLE_CONTENT_FILTER`       | `true`             | Enable PII/secret detection         |

---

## Extending the Gateway

Future knowledge sources can be added following the same pattern:

| Source                           | How to add                                    |
| -------------------------------- | --------------------------------------------- |
| **Git / GitHub**                 | New tool in `app/tools/github_tool.py`        |
| **GitLab**                       | New tool in `app/tools/gitlab_tool.py`        |
| **Confluence / Notion**          | Ingest via `POST /ingest/document` + new tool |
| **Kubernetes**                   | New tool calling `kubectl` or K8s API         |
| **Monitoring (Grafana/Datadog)** | New tool querying the metrics API             |
| **Databases**                    | New tool with read-only SQL queries           |
