# DataPulse AI

An AI-powered document intelligence API. Upload any document, ask questions in plain English, get answers grounded in your actual content - with source citations.

**Live app:** https://datapulse-ui.netlify.app · **API docs:** https://datapulse-ai.fastapicloud.dev/docs · **Frontend code:** [datapulse-ui](https://github.com/Navashub/datapulse-ui)

![The DataPulse AI app answering a question, with its sources alongside](https://raw.githubusercontent.com/Navashub/datapulse-ui/main/src/assets/app-wide.webp)

*The app with sample documents and a sample answer.*

---

## What This Project Does

- Ingests `.txt`, `.md`, and `.pdf` documents
- Extracts and splits text into overlapping chunks
- Converts chunks into embeddings using FastEmbed (BAAI/bge-small-en-v1.5)
- Stores vectors in PostgreSQL with **pgvector** (cosine distance), next to document metadata and query history
- Uses document-type-aware chunking (Markdown headings, PDF pages, plain-text paragraphs)
- Finds passages by meaning **and** by exact words (hybrid search), then reranks them with a cross-encoder
- Answers questions using a RAG (Retrieval-Augmented Generation) pipeline powered by Groq, streamed token by token
- Returns the answer plus the exact source chunks used - no black-box responses
- Gives each visitor their own document library and question history, without accounts

---

## Architecture

```
Upload                                 Question
  │                                       │
  ▼                                       ▼
POST /ingest ──► 202 + job id           POST /query or /query/stream
  │  (background job)                     │
  ▼                                       ▼
extract text                            embed question (FastEmbed)
  │                                       │
  ▼                                       ├──► pgvector search    (meaning)
chunk by document type                    └──► full-text search   (exact words)
  │                                                  │
  ▼                                                  ▼
embed chunks (FastEmbed)                merge (Reciprocal Rank Fusion)
  │                                                  │
  ▼                                                  ▼
PostgreSQL + pgvector  ◄── searched ──  rerank (cross-encoder), keep the best 4
                                                     │
                                                     ▼
                                        Groq LLM ──► answer + sources
                                                     │
                                                     ▼
                                        save to your history
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI |
| Embeddings | FastEmbed - `BAAI/bge-small-en-v1.5` (384 dims, ONNX runtime) |
| Reranking | FastEmbed - `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder |
| LLM / Generation | Groq API - `openai/gpt-oss-120b` |
| Search | pgvector (cosine) + PostgreSQL full-text search |
| Relational database | PostgreSQL via NeonDB |
| ORM + migrations | SQLAlchemy + Alembic |
| PDF parsing | pypdf |
| Deployment | FastAPI Cloud (API), Netlify ([frontend](https://github.com/Navashub/datapulse-ui)) |

---

## Prerequisites

- Python 3.12+
- PostgreSQL 14+ with the pgvector extension **or** a free [NeonDB](https://neon.tech) account
- A free [Groq API key](https://console.groq.com)
- Git

> No Ollama required. All AI models run via Groq's cloud API or locally via FastEmbed's ONNX runtime.

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Navashub/datapulse-ai.git
cd datapulse-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (Git Bash)
source venv/Scripts/activate

# Windows (CMD)
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get a Groq API key

1. Go to [https://console.groq.com](https://console.groq.com) and sign up (free)
2. Click **API Keys → Create API Key**
3. Copy the key - you'll need it in the next step

### 5. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```bash
# Required
DATABASE_URL=postgresql://user:password@ep-xxxx.aws.neon.tech/neondb?sslmode=require
GROQ_API_KEY=your_groq_api_key_here

# Optional - defaults work for local development
GROQ_MODEL=openai/gpt-oss-120b
RAG_TOP_K=4
ENABLE_RERANKING=true
RERANK_TOP_N=12
ENABLE_HYBRID_SEARCH=true
KEYWORD_TOP_N=6
CHUNK_SIZE=500
CHUNK_OVERLAP=50
CHUNKING_STRATEGY=auto
```

### 6. Create the database (local PostgreSQL only)

```bash
psql -U postgres -c "CREATE DATABASE datapulse_db;"
```

Skip this step if you are using NeonDB - your database already exists, and pgvector is available out of the box. The migrations run `CREATE EXTENSION IF NOT EXISTS vector` for you.

### 7. Run database migrations

```bash
python -m alembic upgrade head
```

### 8. Start the API server

```bash
python -m uvicorn app.main:app --reload
```

Open the interactive docs at: **http://localhost:8000/docs**

You should see:
```
============================================================
  DataPulse AI v1.0.0
  LLM (Groq)    : openai/gpt-oss-120b
  Vector store  : PostgreSQL + pgvector
  Chunking      : auto
  Debug mode    : False
============================================================
  Reranking     : Xenova/ms-marco-MiniLM-L-6-v2
DataPulse AI is ready. API docs at /docs
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | GET | Service health check |
| `/api/v1/ingest` | POST | Upload a document; returns `202` with a background job (needs `X-Client-Id`) |
| `/api/v1/ingest/{job_id}` | GET | Poll your upload's status and progress (needs `X-Client-Id`) |
| `/api/v1/query` | POST | Ask a question against your documents and the samples |
| `/api/v1/query/stream` | POST | Same question, answer streamed token by token (Server-Sent Events) |
| `/api/v1/documents` | GET | List your documents and the samples |
| `/api/v1/documents/{document_id}` | GET | Get a single document's metadata |
| `/api/v1/documents/{document_id}` | DELETE | Delete one of your documents and its vectors (needs `X-Client-Id`) |
| `/api/v1/queries` | GET | Your recent questions, answers and sources (needs `X-Client-Id`) |
| `/api/v1/queries/{query_id}` | GET | One of your past questions |
| `/api/v1/queries` | DELETE | Forget your history |
| `/api/v1/analytics` | GET | Usage: totals, response times, top documents, questions per day |

---

## Usage Examples

### Your own library

There are no accounts, so each visitor is identified by a random id sent as `X-Client-Id` (8-64 letters, digits, `-` or `_`). The web app creates one per browser. Everything you upload or ask belongs to that id:

- Lists, questions and analytics only ever use **your documents and the shared samples**.
- Someone else's document gives a `404`, the same as one that doesn't exist.
- **Samples** are visible to everyone and can't be deleted through the API (`403`).

The id works like a password: anyone who has it can open that library, and it can't be recovered if it is lost. Real accounts would replace it with a signed-in user's id.

The examples below use one id throughout:

```bash
ID=$(uuidgen)
```

To turn a document into a sample, or remove one, use SQL: `UPDATE documents SET is_sample = true WHERE id = '...'`.

### Upload a document

Uploads are processed in the background. `POST /ingest` validates the file and returns `202 Accepted` with a job straight away:

```bash
curl -X POST http://localhost:8000/api/v1/ingest -H "X-Client-Id: $ID" \
  -F "file=@your_document.txt"
```

```json
{
  "job_id": "5c1e…",
  "filename": "your_document.txt",
  "status": "queued",
  "stage": null,
  "progress": 0.0,
  "chunks_total": null,
  "chunks_done": 0,
  "document_id": null,
  "error": null
}
```

Poll the job until `status` is `done` (then `document_id` is set) or `failed` (then `error` says why):

```bash
curl http://localhost:8000/api/v1/ingest/<JOB_ID> -H "X-Client-Id: $ID"
```

While it runs, `stage` moves through `extracting → chunking → embedding → storing`, and `chunks_done / chunks_total` tracks embedding, the slowest step. The document and its chunks are written in one transaction at the end, so a failed upload never leaves a half-ingested document. If the server restarts mid-job, the job is reported as failed after 5 minutes without progress.

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/query -H "X-Client-Id: $ID" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main topics in this document?"}'
```

Response:
```json
{
  "query_id": "9a2b3c4d-...",
  "question": "What are the main topics in this document?",
  "answer": "Based on the provided documents, the main topics are...",
  "sources": [
    {
      "chunk_index": 2,
      "text": "The document covers...",
      "document_id": "3f7a1b2c-...",
      "filename": "your_document.txt",
      "score": 0.71,
      "rerank_score": 6.2
    }
  ],
  "chunks_retrieved": 4,
  "response_time_seconds": 2.1,
  "model_used": "openai/gpt-oss-120b",
  "reranking_applied": true
}
```

### Query specific documents

Pass `document_ids` to search only those documents. Leave it out to search all your documents and the samples. IDs you can't see are ignored.

```bash
curl -X POST http://localhost:8000/api/v1/query -H "X-Client-Id: $ID" \
  -H "Content-Type: application/json" \
  -d '{"question": "Compare what these say about data privacy", "document_ids": ["<ID_1>", "<ID_2>"]}'
```

Each source in the response includes a `score`, the cosine similarity between the question and that chunk (1 = identical meaning). The single-document form `"document_id": "<ID>"` still works.

### Stream the answer

`POST /api/v1/query/stream` takes the same body and returns `text/event-stream`. The first event carries the sources, then one event per token, then a final event with the metadata:

```bash
curl -N -X POST http://localhost:8000/api/v1/query/stream -H "X-Client-Id: $ID" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the leave policy?"}'
```

```
data: {"sources": [...], "done": false}
data: {"token": "Employees", "done": false}
data: {"token": " get", "done": false}
...
data: {"done": true, "query_id": "...", "answer": "...", "response_time_seconds": 0.9, "model_used": "openai/gpt-oss-120b"}
```

If nothing relevant is found you get a normal `404` before the stream opens. If the model fails part-way, the last event is `{"error": "...", "done": true}`.

### Your question history

History belongs to the same id. `GET /queries` only returns questions asked with it, and another id gets a `404` for them.

```bash
curl -X POST http://localhost:8000/api/v1/query -H "X-Client-Id: $ID" \
  -H "Content-Type: application/json" -d '{"question": "What is the leave policy?"}'
curl http://localhost:8000/api/v1/queries -H "X-Client-Id: $ID"     # your history
curl -X DELETE http://localhost:8000/api/v1/queries -H "X-Client-Id: $ID"  # forget it
```

Each item includes the sources exactly as they were shown, so a past answer can be displayed again with working citations.

### Usage analytics

`GET /api/v1/analytics` returns aggregates only, never question text:

```json
{
  "documents": 4, "chunks": 339, "queries": 34, "queries_last_7_days": 29,
  "avg_response_time_seconds": 2.6, "p95_response_time_seconds": 6.9,
  "not_found_rate": 0.21, "reranked_rate": 1.0,
  "top_documents": [{"document_id": "...", "filename": "company_handbook.txt", "citations": 12}],
  "queries_per_day": [{"date": "2026-12-21", "queries": 29}, "..."]
}
```

`not_found_rate` is the share of answers where the documents had no answer. It's the simplest retrieval-quality signal to watch: if it rises, retrieval is missing content that exists.

### List all documents

```bash
curl http://localhost:8000/api/v1/documents
```

---

## Project Structure

```
datapulse-ai/
├── app/
│   ├── main.py              # FastAPI app factory, middleware, lifecycle
│   ├── config.py            # All config via environment variables (pydantic-settings)
│   ├── api/deps.py          # X-Client-Id: who is asking
│   ├── api/routes/
│   │   ├── health.py        # GET  /api/v1/health
│   │   ├── ingest.py        # POST /api/v1/ingest
│   │   ├── query.py         # POST /api/v1/query and /query/stream
│   │   ├── queries.py       # GET/DELETE /api/v1/queries (your history)
│   │   ├── analytics.py     # GET /api/v1/analytics
│   │   └── documents.py     # GET / DELETE /api/v1/documents
│   ├── core/
│   │   ├── chunker.py       # Text splitting + PDF extraction
│   │   ├── embeddings.py    # FastEmbed embedding calls
│   │   ├── vector_store.py  # pgvector + full-text search, rank fusion
│   │   ├── reranker.py      # Cross-encoder reranking of retrieved chunks
│   │   ├── ingestion.py     # Background upload jobs (extract → chunk → embed → store)
│   │   └── rag_pipeline.py  # Full RAG flow - retrieve → rerank → augment → generate
│   ├── db/
│   │   ├── database.py      # SQLAlchemy engine + session factory
│   │   ├── models.py        # Document, DocumentChunk (vectors), IngestJob, QueryHistory
│   │   └── crud.py          # All database read/write operations
│   └── schemas/
│       └── schemas.py       # Pydantic request/response schemas
├── tests/
│   ├── test_api.py          # API and pipeline tests, no live services
│   └── test_ownership.py    # Visitors can't reach each other's documents (real Postgres)
├── alembic/                 # Database migrations
├── .env.example             # Config template - copy to .env
├── requirements.txt         # Runtime deps (used by FastAPI Cloud)
├── requirements-dev.txt     # + test deps
└── README.md
```

---

## How RAG Works

**The problem:** An LLM only knows what it was trained on. It cannot answer questions about your specific documents.

**The solution - three steps:**

```
1. RETRIEVE  Hybrid search, two ways at once:
             - pgvector finds the 12 chunks closest in MEANING
               (your question as an embedding vs. each chunk's)
             - Postgres full-text search finds the 6 best matches
               on the WORDS themselves
             The two lists are merged with Reciprocal Rank Fusion.

   RERANK    A cross-encoder reads the question together with each
             of those candidates and scores how well it answers it.
             The best 4 go forward.

2. AUGMENT   Those chunks are injected into the prompt:
             "Answer this using ONLY this information: ..."

3. GENERATE  The Groq LLM reads the context and writes the answer.
             It is reading - not searching - what we give it.
```

**Analogy:** Open-book exam. We find the right pages (retrieval). The LLM reads those pages and writes the answer (generation).

### Why hybrid search?

Vector search matches meaning, which handles paraphrases well, but it can miss exact terms. Ask *"How much annual leave do employees get?"* across a library holding a 276-chunk legal PDF and a short company handbook, and the 12 nearest vectors are all legal clauses about directors and "annual general meetings". The handbook's `Annual leave: 21 working days per year` never reaches the shortlist, and the answer was "I could not find a clear answer". Full-text search finds that chunk from the words alone. With both lists fused, the reranker can pick it, and the answer becomes "21 working days per year [1]".

Fusion uses Reciprocal Rank Fusion (`score = Σ 1/(60 + rank)`). It looks only at positions, because cosine distances and full-text ranks are on unrelated scales. A GIN index on `to_tsvector('english', text)` keeps keyword search fast as the library grows. Only letters and digits from the question reach the `tsquery`, so user input can't inject query operators.

### Why is vector search exact?

Each question searches one visitor's documents plus the samples. An HNSW index finds the nearest ~40 chunks across *everyone's* documents and only then filters by owner, so a small library next to a large one can come back empty. Searching the allowed documents exactly avoids that, and one library is small enough for it to stay fast.

### Why rerank?

Vector search embeds the question and each chunk *separately* and compares the vectors. It's fast enough to scan everything, but it measures "similar topic", not "answers the question". In a legal PDF, a table-of-contents line like `63. Transfer of shares.` sits right next to any question about shares, even though it answers nothing.

A cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, 80 MB, ONNX via FastEmbed, no PyTorch) reads the question and a chunk *together*, which is far more accurate but too slow to run over every chunk. So pgvector casts a wide net (recall) and the reranker picks the best of it (precision).

On "How can shares be transferred to another person?":

| Rank | Vector search only | With reranking |
|---|---|---|
| 1 | `63. Transfer of shares.` (title only) | Directors may require evidence of the transferor's right… |
| 2 | `63. Transfer of shares (1) Shares may be transferred by…` | `63. Transfer of shares (1) Shares may be transferred by…` |
| 3 | `65. Transmission of shares.` (title only) | `65. Transmission of shares: If a member dies…` |

It adds about 0.3 s per question. If the model can't load, retrieval falls back to vector order and the response says `"reranking_applied": false`. Turn it off with `ENABLE_RERANKING=false`.


## Run Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

Expected: 74 passed, 10 skipped. External dependencies (Groq, FastEmbed, PostgreSQL) are mocked so these run without any live services.

The 10 skipped tests check on a real database that visitors can't reach each other's documents. Run them whenever you change how documents are read, against a **local** PostgreSQL server with pgvector:

```bash
TEST_DATABASE_URL=postgresql://postgres@localhost:5432/postgres python -m pytest tests/ -v
```

They create a temporary database and drop it afterwards.

---

## Troubleshooting

### `Could not connect to Groq`
- Check your `GROQ_API_KEY` in `.env`
- Verify it is valid at [https://console.groq.com](https://console.groq.com)

### NeonDB connection timeout
- Make sure `DATABASE_URL` ends with `?sslmode=require`
- NeonDB requires SSL and will silently timeout without it

### `alembic: command not found`
```bash
python -m alembic upgrade head
```

### Port 8000 already in use
```bash
python -m uvicorn app.main:app --reload --port 8001
```

### `type "vector" does not exist`
The pgvector extension is not enabled. Run `python -m alembic upgrade head`, which enables it; on self-hosted PostgreSQL, install pgvector first.

---

## Deployment

The API runs on [FastAPI Cloud](https://fastapicloud.com). The free Hobby plan is enough for it, because nothing is stored on the instance's disk: vectors, metadata and query history all live in Neon PostgreSQL.

```bash
pip install "fastapi[standard]"
fastapi login
python -m alembic upgrade head      # apply migrations first: new code expects the new columns
fastapi deploy                      # finds app/main.py, installs requirements.txt
```

Merging to `main` on GitHub is not proof that the API was deployed. **Deploy the API before any frontend change that depends on it**, then check that the live API has the change. For per-visitor libraries, `X-Client-Id` must be listed under `GET /api/v1/documents` in the [live docs](https://datapulse-ai.fastapicloud.dev/docs).

The `f7a4c2d9e1b6` migration marks every document already in the database as a shared sample that everyone can see. Delete anything that shouldn't be public before running it.

Set the environment variables once (stored encrypted):

```bash
fastapi cloud env set --secret DATABASE_URL "postgresql://..."
fastapi cloud env set --secret GROQ_API_KEY "gsk_..."
```

The frontend is a React app on Netlify at https://datapulse-ui.netlify.app ([source](https://github.com/Navashub/datapulse-ui)).

---

## Known Limits

- **No accounts.** A library is tied to a random id in one browser. Lose the id and you lose the library.
- **No rate limiting.** Anyone can call the public API, and every question uses the Groq quota.
- **Not for confidential documents.** Passages relevant to a question are sent to Groq. Run your own copy, with your own keys, if that matters.
- **Scanned PDFs don't work.** Text is extracted with pypdf and there is no OCR.
- **Answers can be wrong.** Check the cited passage for anything important.

---

## Roadmap

**Done:** pgvector storage, document-aware chunking, background ingestion, streaming answers, reranking, hybrid search, query history and analytics, per-visitor libraries.

**Next:**

- Accounts with JWT authentication ([#3](https://github.com/Navashub/datapulse-ai/issues/3))
- Adaptive retrieval with LangGraph, Self-RAG pattern ([#7](https://github.com/Navashub/datapulse-ai/issues/7))
- Evaluation harness (RAGAS) to measure answer quality
