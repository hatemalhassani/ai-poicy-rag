# AI Policy & Product Helper

A local-first RAG starter with **FastAPI** (backend), **Next.js** (frontend), and **Qdrant** (vector DB). Features real-time **streaming responses**, **query caching with TTL/LRU**, and comprehensive **unit tests**. Runs with one command using Docker Compose.


## Quick start

1) **Copy `.env.example` → `.env`** and edit as needed.

2) **Run everything**:
```bash
docker compose up --build
```
- Frontend: http://localhost:3000  
- Backend:  http://localhost:8000/docs  
- Qdrant:   http://localhost:6333 (UI)

3) **Ingest sample docs** (from the UI Admin tab) or:
```bash
curl -X POST http://localhost:8000/api/ingest
```

4) **Ask a question**:
```bash
curl -X POST http://localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"query":"What’s the shipping SLA to East Malaysia for bulky items?"}'
```

## Offline-friendly
- If you **don’t** set an API key, the backend uses a **deterministic stub LLM** and a **built-in embedding** to keep everything fully local.
- If you set `OPENROUTER_API_KEY` (or configure Ollama), the backend will use real models automatically.
## Key Features
- ✅ **Real-time streaming**: Incremental token delivery via Server-Sent Events (SSE) for responsive UX
- ✅ **Query caching**: In-memory TTL/LRU cache shared between regular and streaming endpoints
- ✅ **Offline-friendly**: No API key required—uses local embeddings + stub LLM by default
- ✅ **Multiple LLM providers**: OpenAI, OpenRouter, or local (configurable via env)
- ✅ **Citation-aware**: Responses include document titles and section references
- ✅ **Comprehensive tests**: 33 unit tests covering RAG, cache, streaming, and API
## Project layout
```
ai-policy-helper/
├─ backend/
│  ├─ app/
│  │  ├─ main.py          # FastAPI app + endpoints (/api/ask, /api/ask/stream, etc.)
│  │  ├─ settings.py      # config/env (LLM_STREAM, CACHE_*, etc.)
│  │  ├─ rag.py           # RAG engine: embeddings, vector store, retrieval, generation, caching
│  │  ├─ models.py        # pydantic request/response schemas
│  │  ├─ ingest.py        # doc loader & chunker
│  │  ├─ __init__.py
│  │  └─ tests/
│  │     ├─ conftest.py        # pytest fixtures
│  │     ├─ test_api.py        # API endpoint tests + streaming/cache integration
│  │     └─ test_rag.py        # RAG engine unit tests (embeddings, store, cache, streaming)
│  ├─ requirements.txt
│  └─ Dockerfile
├─ frontend/
│  ├─ app/
│  │  ├─ page.tsx         # chat UI
│  │  ├─ layout.tsx
│  │  └─ globals.css
│  ├─ components/
│  │  ├─ Chat.tsx
│  │  └─ AdminPanel.tsx
│  ├─ lib/api.ts
│  ├─ package.json
│  ├─ tsconfig.json
│  ├─ next.config.js
│  └─ Dockerfile
├─ data/                  # sample policy docs
├─ docker-compose.yml
├─ Makefile
└─ .env.example
```

## Configuration & Environment

### Streaming (SSE)
```bash
LLM_STREAM=true        # Enable real-time token streaming (default: true)
```

### Query Caching
```bash
CACHE_ENABLED=true           # Enable query result caching (default: true)
CACHE_TTL_SECONDS=300        # Cache entry lifetime; 0 to disable TTL (default: 300)
CACHE_MAX_ENTRIES=128        # Max cached queries; oldest entries evicted when exceeded (default: 128)
```

### LLM Provider
```bash
OPENAI_API_KEY=sk-...              # For OpenAI gpt-4o-mini
OPENROUTER_API_KEY=sk-or-...       # For OpenRouter models
LLM_PROVIDER=openai|openrouter    # Provider selection (auto-detected from keys)
LLM_MODEL=gpt-4o-mini             # Model name for chosen provider
```

## Tests

Comprehensive unit tests covering streaming, caching, RAG engine, and API integration:

```bash
# Run all tests inside backend container
docker compose exec backend python -m pytest app/tests/ -v

# Run specific test file
docker compose exec backend python -m pytest app/tests/test_api.py -v
docker compose exec backend python -m pytest app/tests/test_rag.py -v

# Run with coverage
docker compose exec backend python -m pytest app/tests/ --cov=app --cov-report=term-missing
```

**Test Coverage** (33 tests):
- **API Tests (8)**: Health, ingest/ask, streaming, caching, spacing validation, metrics
- **RAG Engine (25)**:
  - Embeddings & vector store (7 tests)
  - Token coalescing & streaming (4 tests)  
  - Query caching with TTL/LRU/eviction (7 tests)
  - Streaming generation & fallbacks (3 tests)
  - Integration & metrics (2 tests)
  - Stub LLM fallback (2 tests)

**Recent test runs**: All 33 tests pass ✅

## Architecture Highlights

### Streaming (Server-Sent Events)
- Backend `/api/ask/stream` endpoint emits real-time tokens via SSE
- Frontend parser handles event boundaries, concatenated JSON, and partial frames
- Messages render plain text while streaming, switch to markdown on completion
- **Result**: Responsive UI with readable token chunks (min 24 chars) instead of subword fragments

### Caching (TTL + LRU)
- In-memory cache in RAGEngine keyed by (query, k, doc_version, llm_name)
- Shared between `/api/ask` and `/api/ask/stream` endpoints
- Automatic expiration after TTL (configurable, default 300s)
- LRU eviction when cache exceeds max_entries (configurable, default 128)
- Cache invalidated on new doc ingestion (increments doc_version)
- Streamed cached answers replay from cache at full speed
- **Result**: Sub-millisecond repeated questions; reduced LLM latency and cost

### RAG Pipeline
1. **Ingest**: Load docs from `/data`, split into chunks, compute embeddings, store in Qdrant
2. **Retrieve**: Embed query, search vector store for k nearest contexts
3. **Generate**: Combine query + contexts into prompt, call LLM (or stream tokens)
4. **Cite**: Extract source titles/sections from retrieved contexts in response

## Notes
- Keep it simple. For take-home, focus on correctness, citations, and clean code.
- Streaming uses token coalescing to group small deltas into presentation-size chunks.
- Cache checks doc hash version; stale entries auto-expire and are LRU-evicted.

---

## Candidate Instructions (Read Me First)

### Goal
Build a local-first **Policy & Product Helper** using RAG that:
- Ingests the sample docs under `/data`
- Answers questions with **citations** (title + section)
- Exposes metrics and health endpoints
- Provides a minimal **chat UI** and **admin panel**

You have **48 hours** once you start. AI coding tools are allowed.

### Deliverables
1. **GitHub repo link** with your changes.
2. **README** describing setup, architecture, trade-offs, and what you’d ship next.
3. **2–5 minute screen capture** demonstrating ingestion + Q&A + citations.
4. **Tests**: show how to run them and their results (e.g., `pytest -q`).

### Acceptance Checks (we will run)
1. `docker compose up --build` boots **Qdrant + backend + frontend**.
2. Use Admin tab to **ingest** docs without errors.
3. Ask: *“Can a customer return a damaged blender after 20 days?”* → cites **Returns_and_Refunds.md** and **Warranty_Policy.md**.
4. Ask: *“What’s the shipping SLA to East Malaysia for bulky items?”* → cites **Delivery_and_Shipping.md** (mentions bulky item surcharge).
5. Expand a citation chip and see the underlying chunk text.

### Rubric (100 pts)
- **Functionality & correctness (35)** — ingestion, RAG with citations, metrics, health.
- **Code quality & structure (20)** — small functions, separation of concerns, typing, linting.
- **Reproducibility & docs (15)** — clear README, env.example, diagrams.
- **UX & DX polish (10)** — responsive, accessible, solid loading/errors.
- **Testing (10)** — meaningful unit/integration tests that run locally.
- **Performance & observability (10)** — reasonable latency, useful metrics/logs.

### How to Run (Docker)
```bash
# copy env
cp .env.example .env

# run all services
docker compose up --build

# endpoints
# frontend: http://localhost:3000
# backend swagger: http://localhost:8000/docs
# qdrant ui: http://localhost:6333
```

### How to Run (No Docker, optional)
Backend:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir backend
```
Frontend:
```bash
cd frontend
npm install
npm run dev
# open http://localhost:3000
```

### Switching LLMs
- Default is **stub** (deterministic, offline). Use stub mode during development — it requires no API key, runs instantly, and lets you iterate quickly on your RAG pipeline, citations, UI, and tests.
- When you are ready to record your **2–5 minute demo video**, switch to the real LLM by setting `LLM_PROVIDER=openrouter` and `OPENROUTER_API_KEY` in `.env`. An OpenRouter API key is provided, which defaults to GPT-4o-mini. OpenRouter is an all-in-one LLM API key that lets you access different LLMs with the same key.
- **Important**: The API key is shared across all candidates. Please only use it during your demo recording to ensure everyone has a smooth experience.
- To use Ollama: set `LLM_PROVIDER=stub` (keep stub) or extend `rag.py` to add an `OllamaLLM` class.
- Please document any changes you make.

### Vector Store
- Default is **Qdrant** via Docker. Fallback is in-memory if Qdrant isn’t available.
- To switch to in-memory explicitly: `VECTOR_STORE=memory` in `.env`.

### API Reference
- `POST /api/ingest` → `{ indexed_docs, indexed_chunks }`
- `POST /api/ask` body:
  ```json
  { "query": "What's the refund window for Category A?", "k": 4 }
  ```
  Response includes `answer`, `citations[]`, `chunks[]`, `metrics`.
- `GET /api/metrics` → counters + avg latencies
- `GET /api/health` → `{ "status": "ok" }`

### UI Walkthrough
1. Open **http://localhost:3000**.
2. In **Admin** card, click **Ingest sample docs** and then **Refresh metrics**.
3. In **Chat**, ask questions. Click the **source badges** to expand supporting chunks.

### What You Can Modify
- Anything. Improve chunking, reranking (MMR), prompt, UI polish, streaming, caching, guardrails (PDPA masking), feedback logging, small eval script, etc.
- Keep the one-command run and README accurate.

### Constraints & Notes
- Keep keys out of the frontend.
- Validate file types if you extend ingestion to uploads.
- Provide small architecture diagram if you can (ASCII is fine).

### Troubleshooting
- **Qdrant healthcheck failing**: ensure port `6333` is free; re-run compose.
- **CORS**: CORS is configured to `*` in `main.py` for local dev.
- **Embeddings/LLM**: With no keys, stub models run by default so the app always works.

### Submission
- Share GitHub repo link + your short demo video.
- Include any notes on trade-offs and next steps.
