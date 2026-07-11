# DataPulse AI 

An AI-powered document intelligence API. Upload any document, ask questions in plain English, get answers grounded in your actual content - with source citations.

**Live demo:** https://datapulse-ai-zsv7.onrender.com/docs

---

## What This Project Does

- Ingests `.txt`, `.md`, and `.pdf` documents
- Extracts and splits text into overlapping chunks
- Converts chunks into embeddings using FastEmbed (BAAI/bge-small-en-v1.5)
- Stores vectors in a local LanceDB vector store
- Persists document metadata and query history in PostgreSQL
- Answers questions using a RAG (Retrieval-Augmented Generation) pipeline powered by Groq
- Returns the answer plus the exact source chunks used - no black-box responses

---

## Architecture

```
User Question
     │
     ▼
 FastAPI Route ──► embed question (FastEmbed)
                        │
                        ▼
                  LanceDB search ──► top-K relevant chunks
                        │
                        ▼
                  Build prompt (question + chunks)
                        │
                        ▼
                  Groq LLM (llama3-8b-8192) ──► answer
                        │
                        ▼
                 Log to PostgreSQL
                        │
                        ▼
              Return answer + sources
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI |
| Embeddings | FastEmbed - `BAAI/bge-small-en-v1.5` (384 dims, ONNX runtime) |
| LLM / Generation | Groq API - `llama3-8b-8192` |
| Vector database | LanceDB (local file-based, no C++ required) |
| Relational database | PostgreSQL via NeonDB |
| ORM + migrations | SQLAlchemy + Alembic |
| PDF parsing | pypdf |
| Deployment | Render (backend) |

---

## Prerequisites

- Python 3.11+
- PostgreSQL 14+ **or** a free [NeonDB](https://neon.tech) account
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
GROQ_MODEL=llama3-8b-8192
CHROMA_PERSIST_DIRECTORY=./lancedb_data
CHROMA_COLLECTION_NAME=datapulse_documents
RAG_TOP_K=4
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### 6. Create the database (local PostgreSQL only)

```bash
psql -U postgres -c "CREATE DATABASE datapulse_db;"
```

Skip this step if you are using NeonDB - your database already exists.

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
  Groq model    : llama3-8b-8192
  Embed model   : BAAI/bge-small-en-v1.5
  LanceDB path  : ./lancedb_data
============================================================
DataPulse AI is ready. Visit http://localhost:8000/docs
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | GET | Service health check |
| `/api/v1/ingest` | POST | Upload and ingest a document |
| `/api/v1/query` | POST | Ask a question against ingested documents |
| `/api/v1/documents` | GET | List all ingested documents |
| `/api/v1/documents/{document_id}` | GET | Get a single document's metadata |
| `/api/v1/documents/{document_id}` | DELETE | Delete a document and its vectors |

---

## Usage Examples

### Ingest a document

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@your_document.txt"
```

Response:
```json
{
  "document_id": "3f7a1b2c-...",
  "filename": "your_document.txt",
  "file_type": "text",
  "char_count": 4821,
  "chunk_count": 12,
  "message": "Successfully ingested 'your_document.txt' - 12 chunks ready for querying."
}
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/query \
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
      "filename": "your_document.txt"
    }
  ],
  "chunks_retrieved": 4,
  "response_time_seconds": 2.1,
  "model_used": "llama3-8b-8192"
}
```

### Query a specific document

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does this say about data privacy?", "document_id": "<DOCUMENT_ID>"}'
```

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
│   ├── api/routes/
│   │   ├── health.py        # GET  /api/v1/health
│   │   ├── ingest.py        # POST /api/v1/ingest
│   │   ├── query.py         # POST /api/v1/query
│   │   └── documents.py     # GET / DELETE /api/v1/documents
│   ├── core/
│   │   ├── chunker.py       # Text splitting + PDF extraction
│   │   ├── embeddings.py    # FastEmbed embedding calls
│   │   ├── vector_store.py  # LanceDB interface (store, search, delete)
│   │   └── rag_pipeline.py  # Full RAG flow - retrieve → augment → generate
│   ├── db/
│   │   ├── database.py      # SQLAlchemy engine + session factory
│   │   ├── models.py        # Document + QueryHistory ORM models
│   │   └── crud.py          # All database read/write operations
│   └── schemas/
│       └── schemas.py       # Pydantic request/response schemas
├── tests/
│   └── test_api.py          # 18 pytest tests
├── alembic/                 # Database migrations
├── .env.example             # Config template - copy to .env
├── render.yaml              # Render deployment config
├── requirements.txt
└── README.md
```

---

## How RAG Works

**The problem:** An LLM only knows what it was trained on. It cannot answer questions about your specific documents.

**The solution - three steps:**

```
1. RETRIEVE  Your question is converted to a vector (embedding).
             LanceDB finds the chunks most similar in meaning
             to your question from your ingested documents.

2. AUGMENT   Those chunks are injected into the prompt:
             "Answer this using ONLY this information: ..."

3. GENERATE  The Groq LLM reads the context and writes the answer.
             It is reading - not searching - what we give it.
```

**Analogy:** Open-book exam. We find the right pages (retrieval). The LLM reads those pages and writes the answer (generation).


## Run Tests

```bash
python -m pytest tests/ -v
```

Expected: 18 tests, all passing. External dependencies (Groq, LanceDB, PostgreSQL) are mocked so tests run without any live services.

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

### Windows - packages fail to install
```bash
# Install in stages to isolate failures
pip install fastapi uvicorn[standard] pydantic pydantic-settings python-multipart
pip install sqlalchemy alembic psycopg2-binary
pip install python-dotenv httpx==0.27.0 pypdf groq
pip install fastembed lancedb pyarrow
pip install pytest pytest-asyncio
```

---

## Deployment

This project is configured for one-click deployment on [Render](https://render.com).

See `render.yaml` for the full configuration. Set these environment variables in your Render dashboard before deploying:

- `DATABASE_URL` - your NeonDB connection string
- `GROQ_API_KEY` - your Groq API key

Everything else uses the defaults in `render.yaml`.

---

## Roadmap

| Version | Planned |
|---|---|
| `v0.1.0` | Initial release - working RAG API, deployed on Render |
| `v0.2.0` | Reranking step after retrieval |
| `v0.3.0` | Async ingestion with background task queue |
| `v0.4.0` | Query history endpoint + basic analytics |
| `v0.5.0` | Streaming LLM responses |
| `v0.6.0` | LangGraph adaptive retrieval (Self-RAG / CRAG pattern) |
| `v1.0.0` | Evaluation harness (RAGAS), full test coverage, stable API |