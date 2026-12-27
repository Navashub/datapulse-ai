"""
test_api.py — Pytest test suite for DataPulse AI.

TESTING STRATEGY:
  We use FastAPI's TestClient which runs the app in-process —
  no need to spin up a real server. This makes tests fast and
  reliable in CI environments.

  Test categories:
    1. Health check          — always works, no dependencies
    2. Ingest (text file)    — happy path
    3. Ingest validation     — bad inputs return correct errors
    4. Query validation      — bad inputs caught before pipeline runs
    5. Documents listing     — reflects ingested state
    6. Full RAG flow         — ingest then query end-to-end

  We use pytest fixtures to share setup across tests and
  unittest.mock to isolate external dependencies (Groq, PostgreSQL, FastEmbed)
  so tests pass without those services running.
"""

import io
import uuid
import pytest

from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app

# ── Test Client ───────────────────────────────────────────────────────────────
# TestClient wraps the FastAPI app — no real HTTP, no real server.
# Requests go directly through the ASGI interface.
client = TestClient(app)

# A visitor's anonymous id, as the web app sends it
CLIENT = {"X-Client-Id": "0f8e6c2a-5d1b-4c3e-9a7f-2b6d4e8c1a90"}


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_text_file() -> tuple[str, bytes, str]:
    """
    A minimal in-memory text file for upload tests.

    Returns (filename, content_bytes, content_type).
    Using io.BytesIO means no real files on disk during testing.
    """
    content = (
        "DataPulse AI is an AI-powered document intelligence platform. "
        "It allows users to ingest documents and ask questions about them. "
        "The system uses RAG (Retrieval Augmented Generation) to ground answers "
        "in the actual document content rather than LLM training data. "
        "pgvector stores the vector embeddings. Groq serves the language model. "
        "PostgreSQL stores document metadata and query history."
    )
    return ("test_document.txt", content.encode("utf-8"), "text/plain")


@pytest.fixture
def mock_db_session():
    """
    Mock SQLAlchemy session — prevents real DB calls during unit tests.

    For integration tests against a real DB you would use a test
    database and real sessions. For unit tests, mocking is faster
    and avoids environment dependencies.
    """
    mock_session = MagicMock()
    return mock_session


@pytest.fixture
def mock_document():
    """A fake Document ORM object for use in mock return values."""
    doc = MagicMock()
    doc.id = str(uuid.uuid4())
    doc.filename = "test_document.txt"
    doc.file_type = "text"
    doc.char_count = 500
    doc.chunk_count = 3
    doc.vector_store = "pgvector"
    return doc


# ── Test 1: Health Check ──────────────────────────────────────────────────────

class TestHealthEndpoint:
    """
    Health check tests — these should ALWAYS pass regardless of
    whether Groq or PostgreSQL are reachable.
    """

    def test_health_returns_200(self):
        """GET /health must return 200 OK."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_response_shape(self):
        """Response must include all required fields."""
        response = client.get("/api/v1/health")
        data = response.json()

        assert "status" in data
        assert "app_name" in data
        assert "version" in data
        assert "message" in data

    def test_health_status_is_ok(self):
        """Status field must be 'ok' — not 'error' or anything else."""
        response = client.get("/api/v1/health")
        assert response.json()["status"] == "ok"

    def test_health_app_name(self):
        """App name must match config."""
        response = client.get("/api/v1/health")
        assert response.json()["app_name"] == "DataPulse AI"


# ── Test 2: Ingest Validation ─────────────────────────────────────────────────

class TestIngestValidation:
    """
    Test that bad inputs are rejected BEFORE hitting the embedding model or database.
    These tests do not need any external services running.
    """

    def test_ingest_rejects_unsupported_file_type(self):
        """
        .csv files should return 400 Bad Request.
        We validate file type before any expensive processing.
        """
        fake_csv = io.BytesIO(b"col1,col2\nval1,val2")
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("data.csv", fake_csv, "text/csv")},
            headers=CLIENT,
        )
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_ingest_rejects_empty_file(self):
        """
        An empty file should return 400 Bad Request.
        No point chunking or embedding nothing.
        """
        empty_file = io.BytesIO(b"")
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("empty.txt", empty_file, "text/plain")},
            headers=CLIENT,
        )
        assert response.status_code == 400

    def test_ingest_requires_file(self):
        """
        POST /ingest with no file should return 422 Unprocessable Entity.
        FastAPI/Pydantic handles this automatically.
        """
        response = client.post("/api/v1/ingest", headers=CLIENT)
        assert response.status_code == 422


# ── Test 3: Background Ingestion (mocked) ────────────────────────────────────

def make_job(**overrides):
    """A fake IngestJob row."""
    from datetime import datetime, timezone
    job = MagicMock()
    job.id = str(uuid.uuid4())
    job.filename = "test_document.txt"
    job.file_type = "text"
    job.status = "queued"
    job.stage = None
    job.chunks_total = None
    job.chunks_done = 0
    job.document_id = None
    job.error_message = None
    job.created_at = datetime.now(timezone.utc)
    job.updated_at = datetime.now(timezone.utc)
    job.completed_at = None
    for key, value in overrides.items():
        setattr(job, key, value)
    return job


class TestIngestJobs:
    """
    POST /ingest returns 202 with a job at once; the work runs in a
    background task. The job runner and DB writes are mocked here.
    """

    def test_upload_returns_202_with_job(self, sample_text_file):
        filename, content, content_type = sample_text_file
        job = make_job()

        with (
            patch("app.api.routes.ingest.create_ingest_job", return_value=job),
            patch("app.api.routes.ingest.run_ingest_job") as run_job,
        ):
            response = client.post(
                "/api/v1/ingest",
                files={"file": (filename, io.BytesIO(content), content_type)},
                headers=CLIENT,
            )

        assert response.status_code == 202
        data = response.json()
        assert data["job_id"] == job.id
        assert data["status"] == "queued"
        assert data["progress"] == 0.0
        # The background task received the file bytes and detected type
        run_job.assert_called_once_with(job.id, content, filename, "text")

    def test_upload_detects_markdown_case_insensitively(self):
        job = make_job(file_type="markdown")
        with (
            patch("app.api.routes.ingest.create_ingest_job", return_value=job) as create,
            patch("app.api.routes.ingest.run_ingest_job"),
        ):
            client.post("/api/v1/ingest", files={"file": ("NOTES.MD", io.BytesIO(b"# Hi"), "text/markdown")}, headers=CLIENT)
        assert create.call_args.kwargs["file_type"] == "markdown"
        assert create.call_args.kwargs["client_id"] == CLIENT["X-Client-Id"]

    def test_upload_rejects_oversized_file(self):
        big = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
        response = client.post("/api/v1/ingest", files={"file": ("big.txt", big, "text/plain")}, headers=CLIENT)
        assert response.status_code == 413

    def test_upload_needs_an_owner(self):
        """Without an id nobody could ever see the document, so it is refused."""
        with patch("app.api.routes.ingest.create_ingest_job") as create:
            for headers in ({}, {"X-Client-Id": "short"}, {"X-Client-Id": "' OR 1=1 --"}):
                response = client.post(
                    "/api/v1/ingest", files={"file": ("a.txt", io.BytesIO(b"hi"), "text/plain")}, headers=headers
                )
                assert response.status_code == 422
        create.assert_not_called()

    def test_status_unknown_job_returns_404(self):
        with patch("app.api.routes.ingest.get_ingest_job", return_value=None):
            response = client.get("/api/v1/ingest/does-not-exist", headers=CLIENT)
        assert response.status_code == 404

    def test_status_reports_embedding_progress(self):
        job = make_job(status="processing", stage="embedding", chunks_total=100, chunks_done=50)
        with patch("app.api.routes.ingest.get_ingest_job", return_value=job):
            data = client.get(f"/api/v1/ingest/{job.id}", headers=CLIENT).json()
        assert data["stage"] == "embedding"
        assert data["chunks_done"] == 50
        assert 0.5 < data["progress"] < 0.6


class TestIngestionRunner:
    """Unit tests for app.core.ingestion with the database mocked."""

    def test_progress_weights(self):
        from app.core.ingestion import job_progress
        assert job_progress(make_job(status="queued")) == 0.0
        assert job_progress(make_job(status="processing", stage="extracting")) < 0.1
        assert job_progress(make_job(status="processing", stage="embedding", chunks_total=10, chunks_done=10)) == 0.95
        assert job_progress(make_job(status="done")) == 1.0
        assert job_progress(make_job(status="failed")) == 0.0

    def test_stale_job_is_marked_failed(self):
        from datetime import datetime, timedelta, timezone
        from app.core.ingestion import mark_if_stale
        job = make_job(status="processing", updated_at=datetime.now(timezone.utc) - timedelta(minutes=10))
        mark_if_stale(MagicMock(), job)
        assert job.status == "failed"
        assert "interrupted" in job.error_message

    def test_recent_job_is_left_alone(self):
        from app.core.ingestion import mark_if_stale
        job = make_job(status="processing")
        mark_if_stale(MagicMock(), job)
        assert job.status == "processing"

    def test_successful_run_marks_job_done(self):
        from app.core import ingestion
        job = make_job(client_id="owner-of-the-upload")
        db = MagicMock()
        db.get.return_value = job

        with (
            patch.object(ingestion, "SessionLocal", return_value=db),
            patch.object(ingestion, "extract_text_from_file", return_value="Some text " * 50),
            patch.object(ingestion, "chunk_document", return_value=["a", "b", "c"]),
            patch.object(ingestion, "embed_batch", return_value=[[0.1] * 384] * 3),
            patch.object(ingestion, "store_chunks") as store,
            patch.object(ingestion, "create_document") as create_doc,
        ):
            ingestion.run_ingest_job(job.id, b"bytes", "test.txt", "text")

        assert job.status == "done"
        assert job.document_id is not None
        assert job.chunks_total == 3
        assert store.call_args.kwargs["document_id"] == job.document_id
        assert create_doc.call_args.kwargs["chunk_count"] == 3
        assert create_doc.call_args.kwargs["client_id"] == "owner-of-the-upload"
        db.close.assert_called_once()

    def test_unreadable_file_marks_job_failed_with_reason(self):
        from app.core import ingestion
        job = make_job()
        db = MagicMock()
        db.get.return_value = job

        with (
            patch.object(ingestion, "SessionLocal", return_value=db),
            patch.object(ingestion, "extract_text_from_file", side_effect=ValueError("Could not read PDF")),
        ):
            ingestion.run_ingest_job(job.id, b"bytes", "bad.pdf", "pdf")

        assert job.status == "failed"
        assert job.error_message == "Could not read PDF"
        db.rollback.assert_called_once()

    def test_unexpected_error_is_not_leaked(self):
        from app.core import ingestion
        job = make_job()
        db = MagicMock()
        db.get.return_value = job

        with (
            patch.object(ingestion, "SessionLocal", return_value=db),
            patch.object(ingestion, "extract_text_from_file", return_value="text"),
            patch.object(ingestion, "chunk_document", return_value=["a"]),
            patch.object(ingestion, "embed_batch", side_effect=RuntimeError("onnx exploded at 0x1234")),
        ):
            ingestion.run_ingest_job(job.id, b"bytes", "a.txt", "text")

        assert job.status == "failed"
        assert "0x1234" not in job.error_message


# ── Test 4: Query Validation ──────────────────────────────────────────────────

class TestQueryValidation:
    """
    Test that invalid query requests are rejected before hitting the pipeline.
    Pydantic handles most of this — we verify the behaviour here.
    """

    def test_query_rejects_empty_question(self):
        """
        A question shorter than 3 characters should return 422.
        Defined by min_length=3 in QueryRequest schema.
        """
        response = client.post(
            "/api/v1/query",
            json={"question": "Hi"},
        )
        assert response.status_code == 422

    def test_query_rejects_missing_question(self):
        """POST /query with no body should return 422."""
        response = client.post("/api/v1/query", json={})
        assert response.status_code == 422

    def test_query_rejects_top_k_out_of_range(self):
        """
        top_k must be between 1 and 10.
        Values outside this range return 422.
        """
        response = client.post(
            "/api/v1/query",
            json={"question": "What is DataPulse AI?", "top_k": 99},
        )
        assert response.status_code == 422

    def test_query_accepts_valid_request_shape(self):
        """
        A well-formed request should NOT be rejected at validation.
        We mock the pipeline so this tests the route layer only,
        not the actual RAG execution.
        """
        mock_response = MagicMock()
        mock_response.model_dump.return_value = {
            "query_id": str(uuid.uuid4()),
            "question": "What is DataPulse AI?",
            "answer": "DataPulse AI is a document intelligence platform.",
            "sources": [],
            "chunks_retrieved": 2,
            "response_time_seconds": 1.23,
            "model_used": "llama3.2",
        }

        with patch("app.api.routes.query.run_rag_pipeline", return_value=mock_response):
            response = client.post(
                "/api/v1/query",
                json={"question": "What is DataPulse AI?"},
            )

        # Should not be a validation error — the pipeline mock handles the rest
        assert response.status_code != 422

    def test_query_passes_selected_documents_to_pipeline(self):
        """document_ids from the request must reach the pipeline as its scope."""
        mock_response = MagicMock()
        mock_response.model_dump.return_value = {
            "query_id": str(uuid.uuid4()),
            "question": "Compare these documents",
            "answer": "...",
            "sources": [],
            "chunks_retrieved": 0,
            "response_time_seconds": 0.5,
            "model_used": "openai/gpt-oss-120b",
        }

        with patch("app.api.routes.query.run_rag_pipeline", return_value=mock_response) as run:
            client.post(
                "/api/v1/query",
                json={"question": "Compare these documents", "document_ids": ["a", "b"]},
            )

        assert run.call_args.kwargs["document_ids"] == ["a", "b"]

    def test_query_rejects_too_many_documents(self):
        """More than 50 document_ids must be rejected at validation."""
        response = client.post(
            "/api/v1/query",
            json={"question": "Too many", "document_ids": [str(i) for i in range(51)]},
        )
        assert response.status_code == 422


def _sse_events(body: str) -> list[dict]:
    import json
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def _groq_stream(tokens):
    """A fake Groq streaming response: an iterable of delta chunks."""
    chunks = []
    for tok in tokens:
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = tok
        chunks.append(chunk)
    return chunks


from app.core.rag_pipeline import Retrieved  # noqa: E402

RETRIEVED = [{
    "chunk_index": 0, "text": "Falcon launches on 14 March.",
    "document_id": "doc-1", "filename": "falcon.md", "distance": 0.2,
}]


class TestQueryStream:
    """POST /query/stream sends Server-Sent Events: sources, tokens, then done."""

    def test_streams_sources_tokens_and_final_event(self):
        groq = MagicMock()
        groq.chat.completions.create.return_value = _groq_stream(["Falcon ", "launches ", None, "on 14 March [1]."])
        with patch("app.api.routes.query.retrieve_context", return_value=Retrieved(RETRIEVED, False)), \
             patch("app.core.rag_pipeline._groq_client", return_value=groq), \
             patch("app.core.rag_pipeline.SessionLocal"), \
             patch("app.core.rag_pipeline.crud.create_query_history") as log:
            response = client.post("/api/v1/query/stream", json={"question": "When does Falcon launch?"})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _sse_events(response.text)
        assert events[0]["done"] is False
        assert events[0]["sources"][0]["filename"] == "falcon.md"
        assert events[0]["sources"][0]["score"] == 0.8
        assert [e["token"] for e in events[1:-1]] == ["Falcon ", "launches ", "on 14 March [1]."]
        assert events[-1]["done"] is True
        assert events[-1]["answer"] == "Falcon launches on 14 March [1]."
        assert groq.chat.completions.create.call_args.kwargs["stream"] is True
        assert log.call_args.kwargs["answer"] == "Falcon launches on 14 March [1]."

    def test_nothing_found_is_a_plain_404(self):
        with patch("app.api.routes.query.retrieve_context", side_effect=ValueError("No relevant content found.")):
            response = client.post("/api/v1/query/stream", json={"question": "Anything?"})
        assert response.status_code == 404
        assert "No relevant content" in response.json()["detail"]

    def test_llm_failure_becomes_an_error_event(self):
        groq = MagicMock()
        groq.chat.completions.create.side_effect = RuntimeError("secret upstream detail")
        with patch("app.api.routes.query.retrieve_context", return_value=Retrieved(RETRIEVED, False)), \
             patch("app.core.rag_pipeline._groq_client", return_value=groq):
            response = client.post("/api/v1/query/stream", json={"question": "When does Falcon launch?"})
        events = _sse_events(response.text)
        assert events[-1]["done"] is True
        assert "error" in events[-1]
        assert "secret" not in response.text

    def test_logging_failure_does_not_break_the_answer(self):
        groq = MagicMock()
        groq.chat.completions.create.return_value = _groq_stream(["Hi."])
        with patch("app.api.routes.query.retrieve_context", return_value=Retrieved(RETRIEVED, False)), \
             patch("app.core.rag_pipeline._groq_client", return_value=groq), \
             patch("app.core.rag_pipeline.SessionLocal", side_effect=RuntimeError("db down")):
            response = client.post("/api/v1/query/stream", json={"question": "Say hi"})
        events = _sse_events(response.text)
        assert events[-1]["done"] is True and events[-1]["answer"] == "Hi."

    def test_validation_still_applies(self):
        response = client.post("/api/v1/query/stream", json={"question": ""})
        assert response.status_code == 422


def _db_with_documents(*ids: str) -> MagicMock:
    """A session whose visible-documents query returns these ids."""
    db = MagicMock()
    db.scalars.return_value = list(ids)
    return db


def _candidates(n: int) -> list[dict]:
    return [
        {"chunk_index": i, "text": f"chunk {i}", "document_id": "d", "filename": "f.txt", "distance": 0.1 + i / 100}
        for i in range(n)
    ]


class TestReranking:
    """A cross-encoder re-orders vector candidates; failures fall back safely."""

    def test_keeps_the_best_scored_chunks_in_score_order(self):
        from app.core.reranker import rerank_chunks
        model = MagicMock()
        model.rerank.return_value = iter([-5.0, 1.0, -9.0, 7.5, 0.2, -1.0])
        with patch("app.core.reranker.get_reranker", return_value=model):
            kept, reranked = rerank_chunks("q", _candidates(6), top_k=3)
        assert reranked is True
        assert [c["chunk_index"] for c in kept] == [3, 1, 4]
        assert kept[0]["rerank_score"] == 7.5
        assert model.rerank.call_args.args[1] == [f"chunk {i}" for i in range(6)]

    def test_falls_back_to_vector_order_when_the_model_fails(self):
        from app.core.reranker import rerank_chunks
        with patch("app.core.reranker.get_reranker", side_effect=RuntimeError("download failed")):
            kept, reranked = rerank_chunks("q", _candidates(6), top_k=3)
        assert reranked is False
        assert [c["chunk_index"] for c in kept] == [0, 1, 2]
        assert "rerank_score" not in kept[0]

    def test_falls_back_when_score_count_is_wrong(self):
        from app.core.reranker import rerank_chunks
        model = MagicMock()
        model.rerank.return_value = iter([1.0])
        with patch("app.core.reranker.get_reranker", return_value=model):
            kept, reranked = rerank_chunks("q", _candidates(4), top_k=2)
        assert reranked is False and len(kept) == 2

    def test_retrieval_widens_the_net_then_trims(self):
        from app.core import rag_pipeline
        with patch.object(rag_pipeline, "embed_query", return_value=[0.0] * 384), \
             patch.object(rag_pipeline, "search_similar_chunks", return_value=_candidates(12)) as search, \
             patch.object(rag_pipeline, "search_keyword_chunks", return_value=[]), \
             patch.object(rag_pipeline, "rerank_chunks", side_effect=lambda q, c, k: (c[:k], True)) as rerank:
            result = rag_pipeline.retrieve_context("q", _db_with_documents("d"), None, 4)
        assert search.call_args.kwargs["top_k"] == 12
        assert rerank.call_args.args[2] == 4
        assert len(result.chunks) == 4 and result.reranked is True

    def test_reranking_can_be_switched_off(self):
        from app.core import rag_pipeline
        settings = rag_pipeline.get_settings().model_copy(update={"enable_reranking": False})
        with patch.object(rag_pipeline, "get_settings", return_value=settings), \
             patch.object(rag_pipeline, "embed_query", return_value=[0.0] * 384), \
             patch.object(rag_pipeline, "search_similar_chunks", return_value=_candidates(4)) as search, \
             patch.object(rag_pipeline, "search_keyword_chunks", return_value=[]), \
             patch.object(rag_pipeline, "rerank_chunks") as rerank:
            result = rag_pipeline.retrieve_context("q", _db_with_documents("d"), None, 4)
        assert search.call_args.kwargs["top_k"] == 4
        rerank.assert_not_called()
        assert result.reranked is False

    def test_stream_reports_reranking_and_scores(self):
        groq = MagicMock()
        groq.chat.completions.create.return_value = _groq_stream(["Ok."])
        chunks = [{**RETRIEVED[0], "rerank_score": 6.2}]
        with patch("app.api.routes.query.retrieve_context", return_value=Retrieved(chunks, True)), \
             patch("app.core.rag_pipeline._groq_client", return_value=groq), \
             patch("app.core.rag_pipeline.SessionLocal"), \
             patch("app.core.rag_pipeline.crud.create_query_history"):
            response = client.post("/api/v1/query/stream", json={"question": "When does Falcon launch?"})
        events = _sse_events(response.text)
        assert events[0]["reranking_applied"] is True
        assert events[0]["sources"][0]["rerank_score"] == 6.2
        assert events[-1]["reranking_applied"] is True


class TestQueryScope:
    """QueryRequest.scope() merges the legacy and list forms of the filter."""

    def test_no_filter_means_all_documents(self):
        from app.schemas.schemas import QueryRequest
        assert QueryRequest(question="What is this?").scope() is None

    def test_legacy_single_document_id(self):
        from app.schemas.schemas import QueryRequest
        assert QueryRequest(question="What is this?", document_id="a").scope() == ["a"]

    def test_merges_and_deduplicates(self):
        from app.schemas.schemas import QueryRequest
        req = QueryRequest(question="What is this?", document_ids=["a", "b"], document_id="a")
        assert req.scope() == ["a", "b"]

    def test_empty_list_means_all_documents(self):
        from app.schemas.schemas import QueryRequest
        assert QueryRequest(question="What is this?", document_ids=[]).scope() is None


# ── Test 5: Chunker Unit Tests ────────────────────────────────────────────────

class TestChunker:
    """
    Unit tests for the text chunking utility.
    Pure Python — no mocking, no external services needed.
    """

    def test_chunk_text_basic_split(self):
        """A long string must be split into multiple chunks."""
        from app.core.chunker import chunk_text

        text = "word " * 300  # 1500 characters
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)

        assert len(chunks) > 1
        assert all(isinstance(c, str) for c in chunks)
        assert all(len(c) > 0 for c in chunks)

    def test_chunk_text_empty_input(self):
        """Empty string must return an empty list, not raise an error."""
        from app.core.chunker import chunk_text

        chunks = chunk_text("", chunk_size=500, chunk_overlap=50)
        assert chunks == []

    def test_chunk_text_short_input(self):
        """Text shorter than chunk_size must return exactly one chunk."""
        from app.core.chunker import chunk_text

        text = "This is a short document."
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)

        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunk_overlap_invalid(self):
        """chunk_overlap >= chunk_size must raise ValueError."""
        from app.core.chunker import chunk_text

        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("some text", chunk_size=100, chunk_overlap=100)

    def test_extract_text_from_txt(self):
        """UTF-8 text bytes must be decoded correctly."""
        from app.core.chunker import extract_text_from_file

        content = "Hello, DataPulse AI!".encode("utf-8")
        result = extract_text_from_file(content, "text")

        assert result == "Hello, DataPulse AI!"

    def test_extract_text_unsupported_type(self):
        """Unsupported file type must raise ValueError."""
        from app.core.chunker import extract_text_from_file

        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_text_from_file(b"data", "csv")


class TestMarkdownHeadings:
    """A title on its own must not become a content-free chunk."""

    def test_heading_only_section_joins_the_next_section(self):
        from app.core.chunker import chunk_markdown
        text = "# Project Falcon\n\n## Summary\nFalcon is a support assistant.\n\n## Budget\nKES 2.4 million."
        chunks = chunk_markdown(text, chunk_size=500, chunk_overlap=50)
        assert chunks[0].startswith("# Project Falcon\n## Summary")
        assert "support assistant" in chunks[0]
        assert not any(c.strip() == "# Project Falcon" for c in chunks)

    def test_trailing_heading_is_kept(self):
        from app.core.chunker import chunk_markdown
        chunks = chunk_markdown("## Intro\nHello there.\n\n## Appendix", chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0].endswith("## Appendix")


class TestStructureChunking:
    """Short numbered lines (e.g. a table of contents) are packed together."""

    def test_short_sections_are_packed(self):
        from app.core.chunker import chunk_by_structure
        toc = "\n".join(f"{n}. Title number {n} about shares." for n in range(1, 41))
        chunks = chunk_by_structure(toc, chunk_size=500, chunk_overlap=50)
        assert len(chunks) < 10
        assert all(len(c) <= 500 for c in chunks)
        assert "1. Title number 1" in chunks[0] and "2. Title number 2" in chunks[0]

    def test_long_sections_still_split(self):
        from app.core.chunker import chunk_by_structure
        text = "1. Intro\n" + ("word " * 300) + "\n2. Next\nShort body."
        chunks = chunk_by_structure(text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) >= 3
        assert chunks[-1].startswith("2. Next")


class TestPrompt:
    def test_prompt_numbers_sources_and_allows_partial_answers(self):
        from app.core.rag_pipeline import build_rag_prompt
        prompt = build_rag_prompt(
            "When is launch and what is the budget?",
            [{"filename": "a.md", "text": "Budget: KES 2.4M"}, {"filename": "b.md", "text": "Owner: data team"}],
        )
        assert "[1] a.md" in prompt and "[2] b.md" in prompt
        assert "answer only part of the question" in prompt
        assert "[1]" in prompt.split("SOURCES:")[0]  # citation instruction precedes sources


# ── Test 6: Documents Endpoint ────────────────────────────────────────────────

class TestDocumentsEndpoint:
    """Tests for GET /documents — verifies the listing endpoint shape."""

    def test_documents_returns_200(self):
        """GET /documents must always return 200, even if list is empty."""
        with patch("app.api.routes.documents.get_all_documents", return_value=[]):
            response = client.get("/api/v1/documents")

        assert response.status_code == 200

    def test_documents_response_shape(self):
        """Response must include 'total' and 'documents' keys."""
        with patch("app.api.routes.documents.get_all_documents", return_value=[]):
            response = client.get("/api/v1/documents")

        data = response.json()
        assert "total" in data
        assert "documents" in data
        assert isinstance(data["documents"], list)

    def test_documents_total_matches_list_length(self):
        """'total' field must equal the length of 'documents' list."""
        with patch("app.api.routes.documents.get_all_documents", return_value=[]):
            response = client.get("/api/v1/documents")

        data = response.json()
        assert data["total"] == len(data["documents"])

    def test_get_document_by_invalid_id_returns_404(self):
        """Requesting a non-existent document ID must return 404."""
        fake_id = str(uuid.uuid4())
        with patch("app.api.routes.documents.get_document_by_id", return_value=None):
            response = client.get(f"/api/v1/documents/{fake_id}")

        assert response.status_code == 404


# ── History & analytics ───────────────────────────────────────────────────────

def _history_row(**overrides):
    from datetime import datetime, timezone
    row = MagicMock()
    row.id = "q-1"
    row.question = "When does Falcon launch?"
    row.answer = "On 14 March [1]."
    row.sources = [{"chunk_index": 0, "text": "Launch: 14 March", "document_id": "d1",
                    "filename": "falcon.md", "score": 0.8, "rerank_score": 5.1}]
    row.document_ids = ["d1"]
    row.chunks_retrieved = 1
    row.response_time_seconds = 1.2
    row.model_used = "openai/gpt-oss-120b"
    row.reranking_applied = True
    row.created_at = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    for k, v in overrides.items():
        setattr(row, k, v)
    return row


class TestQueryHistory:
    """GET/DELETE /queries only ever touch the caller's own history."""

    def test_lists_only_the_callers_queries(self):
        with patch("app.api.routes.queries.crud.list_client_queries", return_value=(1, [_history_row()])) as lst:
            response = client.get("/api/v1/queries?limit=5&offset=10", headers=CLIENT)
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert body["items"][0]["query_id"] == "q-1"
        assert body["items"][0]["sources"][0]["rerank_score"] == 5.1
        assert lst.call_args.args[1] == CLIENT["X-Client-Id"]
        assert lst.call_args.kwargs == {"limit": 5, "offset": 10}

    def test_older_rows_without_details_still_serialise(self):
        old = _history_row(sources=None, document_ids=None, model_used=None, reranking_applied=None)
        with patch("app.api.routes.queries.crud.list_client_queries", return_value=(1, [old])):
            item = client.get("/api/v1/queries", headers=CLIENT).json()["items"][0]
        assert item["sources"] == [] and item["model_used"] is None

    def test_client_id_is_required(self):
        assert client.get("/api/v1/queries").status_code == 422

    def test_malformed_client_id_is_rejected(self):
        response = client.get("/api/v1/queries", headers={"X-Client-Id": "not valid!"})
        assert response.status_code == 422

    def test_limit_is_capped(self):
        assert client.get("/api/v1/queries?limit=500", headers=CLIENT).status_code == 422

    def test_someone_elses_query_is_not_found(self):
        with patch("app.api.routes.queries.crud.get_client_query", return_value=None) as get:
            response = client.get("/api/v1/queries/q-1", headers=CLIENT)
        assert response.status_code == 404
        assert get.call_args.args[1:] == (CLIENT["X-Client-Id"], "q-1")

    def test_clear_history(self):
        with patch("app.api.routes.queries.crud.delete_client_queries", return_value=3) as clear:
            response = client.delete("/api/v1/queries", headers=CLIENT)
        assert response.status_code == 204
        assert clear.call_args.args[1] == CLIENT["X-Client-Id"]

    def test_query_logs_the_client_id(self):
        mock_response = MagicMock()
        mock_response.model_dump.return_value = {
            "query_id": "q", "question": "Hi there", "answer": "...", "sources": [],
            "chunks_retrieved": 0, "response_time_seconds": 0.1, "model_used": "m",
        }
        with patch("app.api.routes.query.run_rag_pipeline", return_value=mock_response) as run:
            client.post("/api/v1/query", json={"question": "Hi there"}, headers=CLIENT)
        assert run.call_args.kwargs["client_id"] == CLIENT["X-Client-Id"]

    def test_stream_logs_sources_and_client_id(self):
        groq = MagicMock()
        groq.chat.completions.create.return_value = _groq_stream(["Ok."])
        with patch("app.api.routes.query.retrieve_context", return_value=Retrieved(RETRIEVED, True)), \
             patch("app.core.rag_pipeline._groq_client", return_value=groq), \
             patch("app.core.rag_pipeline.SessionLocal"), \
             patch("app.core.rag_pipeline.crud.create_query_history") as log:
            client.post("/api/v1/query/stream", json={"question": "When does Falcon launch?",
                                                       "document_ids": ["doc-1"]}, headers=CLIENT)
        kw = log.call_args.kwargs
        assert kw["client_id"] == CLIENT["X-Client-Id"]
        assert kw["document_ids"] == ["doc-1"]
        assert kw["sources"][0]["filename"] == "falcon.md"
        assert kw["reranking_applied"] is True


class TestAnalytics:
    """GET /analytics returns aggregates only."""

    def test_returns_aggregates(self):
        from datetime import date
        stats = {
            "documents": 4, "chunks": 339, "queries": 12, "queries_last_7_days": 9,
            "avg_response_time_seconds": 1.4, "p95_response_time_seconds": 3.2,
            "not_found_rate": 0.25, "reranked_rate": 0.5,
            "top_documents": [{"document_id": "d1", "filename": "handbook.txt", "citations": 5}],
            "queries_per_day": [{"date": date(2026, 12, 21), "queries": 9}],
        }
        with patch("app.api.routes.analytics.crud.get_analytics", return_value=stats):
            response = client.get("/api/v1/analytics")
        assert response.status_code == 200
        body = response.json()
        assert body["top_documents"][0]["filename"] == "handbook.txt"
        assert body["queries_per_day"][0] == {"date": "2026-12-21", "queries": 9}
        assert "question" not in response.text

    def test_empty_service(self):
        stats = {
            "documents": 0, "chunks": 0, "queries": 0, "queries_last_7_days": 0,
            "avg_response_time_seconds": None, "p95_response_time_seconds": None,
            "not_found_rate": None, "reranked_rate": None, "top_documents": [], "queries_per_day": [],
        }
        with patch("app.api.routes.analytics.crud.get_analytics", return_value=stats):
            assert client.get("/api/v1/analytics").status_code == 200

    def test_daily_counts_fill_missing_days(self):
        from datetime import date
        from app.db.crud import fill_daily_counts
        days = fill_daily_counts({date(2026, 12, 19): 3, date(2026, 12, 21): 1}, today=date(2026, 12, 21))
        assert len(days) == 7
        assert days[0]["date"] == date(2026, 12, 15)
        assert [d["queries"] for d in days] == [0, 0, 0, 0, 3, 0, 1]


class TestHybridSearch:
    """Keyword (full-text) candidates are fused with vector candidates."""

    def test_tsquery_keeps_only_words(self):
        from app.core.vector_store import keyword_tsquery
        assert keyword_tsquery("How much annual leave?") == "how | much | annual | leave"
        # tsquery operators and quotes from user input never reach Postgres
        assert keyword_tsquery("leave' & !(salary) | <-> :*") == "leave | salary"
        assert keyword_tsquery("Leave LEAVE leave") == "leave"
        assert keyword_tsquery("?! a") is None

    def test_tsquery_is_capped(self):
        from app.core.vector_store import keyword_tsquery
        q = " ".join(f"word{i}" for i in range(100))
        assert keyword_tsquery(q).count("|") == 31

    def test_rrf_rewards_chunks_found_by_both(self):
        from app.core.vector_store import fuse_rankings
        vec = _candidates(4)                       # chunks 0,1,2,3
        kw = [_candidates(4)[3], {**_candidates(1)[0], "chunk_index": 99}]  # 3, then a new one
        fused = fuse_rankings(vec, kw)
        ids = [c["chunk_index"] for c in fused]
        assert ids[0] == 3                         # in both lists → first
        assert sorted(ids) == [0, 1, 2, 3, 99]     # union, no duplicates

    def test_keyword_only_chunk_reaches_the_reranker(self):
        from app.core import rag_pipeline
        handbook = {"chunk_index": 7, "text": "Annual leave: 21 working days", "document_id": "hb",
                    "filename": "company_handbook.txt", "distance": 0.5}
        with patch.object(rag_pipeline, "embed_query", return_value=[0.0] * 384), \
             patch.object(rag_pipeline, "search_similar_chunks", return_value=_candidates(12)), \
             patch.object(rag_pipeline, "search_keyword_chunks", return_value=[handbook]) as kw, \
             patch.object(rag_pipeline, "rerank_chunks", side_effect=lambda q, c, k: (c[:k], True)) as rerank:
            rag_pipeline.retrieve_context("How much annual leave?", _db_with_documents("hb", "d"), ["hb", "d"], 4)
        candidates = rerank.call_args.args[1]
        assert handbook in candidates and len(candidates) == 13
        assert kw.call_args.kwargs["document_ids"] == ["hb", "d"]
        assert kw.call_args.kwargs["top_k"] == 6

    def test_keyword_failure_falls_back_to_vector(self):
        from app.core import rag_pipeline
        db = _db_with_documents("d")
        with patch.object(rag_pipeline, "embed_query", return_value=[0.0] * 384), \
             patch.object(rag_pipeline, "search_similar_chunks", return_value=_candidates(12)), \
             patch.object(rag_pipeline, "search_keyword_chunks", side_effect=RuntimeError("fts broke")), \
             patch.object(rag_pipeline, "rerank_chunks", side_effect=lambda q, c, k: (c[:k], True)) as rerank:
            result = rag_pipeline.retrieve_context("q", db, None, 4)
        assert len(rerank.call_args.args[1]) == 12
        assert len(result.chunks) == 4
        db.rollback.assert_called_once()

    def test_hybrid_can_be_switched_off(self):
        from app.core import rag_pipeline
        settings = rag_pipeline.get_settings().model_copy(update={"enable_hybrid_search": False})
        with patch.object(rag_pipeline, "get_settings", return_value=settings), \
             patch.object(rag_pipeline, "embed_query", return_value=[0.0] * 384), \
             patch.object(rag_pipeline, "search_similar_chunks", return_value=_candidates(12)), \
             patch.object(rag_pipeline, "search_keyword_chunks") as kw, \
             patch.object(rag_pipeline, "rerank_chunks", side_effect=lambda q, c, k: (c[:k], True)):
            rag_pipeline.retrieve_context("q", _db_with_documents("d"), None, 4)
        kw.assert_not_called()

    def test_nothing_is_searched_when_no_document_is_visible(self):
        from app.core import rag_pipeline
        with patch.object(rag_pipeline, "search_similar_chunks") as vector, \
             patch.object(rag_pipeline, "search_keyword_chunks") as keyword, \
             pytest.raises(ValueError, match="No relevant content"):
            rag_pipeline.retrieve_context("q", _db_with_documents(), ["someone-elses"], 4, "visitor-1234")
        vector.assert_not_called()
        keyword.assert_not_called()
