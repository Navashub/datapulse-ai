"""
schemas.py — Pydantic schemas for request validation and response serialization.

These are DIFFERENT from SQLAlchemy models (db/models.py):
  - SQLAlchemy models   : define the DATABASE table structure
  - Pydantic schemas    : define the API request/response shape

Why separate? Because what the API accepts/returns is often different
from what the database stores. For example, the API never exposes
internal IDs in requests, and never returns raw DB objects directly.
"""

from pydantic import BaseModel, Field
from datetime import date, datetime
from typing import Literal


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Response schema for GET /health"""
    status: str
    app_name: str
    version: str
    message: str


# ── Document Ingest ───────────────────────────────────────────────────────────

class IngestJobResponse(BaseModel):
    """
    Status of a background ingestion job.

    Returned by POST /ingest (202, status "queued") and by
    GET /ingest/{job_id}, which clients poll until status is
    "done" (document_id is set) or "failed" (error explains why).
    """
    job_id: str
    filename: str
    file_type: str
    status: Literal["queued", "processing", "done", "failed"]
    stage: Literal["extracting", "chunking", "embedding", "storing"] | None = None
    progress: float = Field(description="Overall progress from 0 to 1")
    chunks_total: int | None = None
    chunks_done: int = 0
    document_id: str | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


# ── Document Listing ──────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    """
    Represents a single document in the GET /documents response.

    We deliberately exclude the full text — returning it would make
    the response enormous for large documents.
    """
    id: str
    filename: str
    file_type: str
    char_count: int
    chunk_count: int
    vector_store: str
    created_at: datetime
    is_sample: bool = Field(False, description="Shared with everyone and read-only")

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    """Wrapper for the list of documents — makes it easy to add pagination later."""
    total: int
    documents: list[DocumentResponse]


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Request body for POST /query.

    question     : the natural language question to answer
    document_ids : optional — search only within these documents.
                   If omitted (and no document_id), search ALL documents.
    document_id  : optional, single-document form kept for older clients.
    top_k        : how many chunks to retrieve — overrides the server default.
    """
    question: str = Field(
        ...,                          # ... means required — no default
        min_length=3,
        max_length=1000,
        description="The question to ask about your documents",
        examples=["What are the key findings in this report?"],
    )
    document_ids: list[str] | None = Field(
        default=None,
        max_length=50,
        description="Scope the search to these document IDs (optional)",
    )
    document_id: str | None = Field(
        default=None,
        description="Scope the search to one document ID (optional, legacy)",
    )
    top_k: int = Field(
        default=4,
        ge=1,                         # ge = greater than or equal to
        le=10,                        # le = less than or equal to
        description="Number of document chunks to retrieve (1–10)",
    )

    def scope(self) -> list[str] | None:
        """Document IDs to search, merging both fields; None means all."""
        ids = list(self.document_ids or [])
        if self.document_id:
            ids.append(self.document_id)
        return list(dict.fromkeys(ids)) or None


class SourceChunk(BaseModel):
    """
    A single retrieved chunk shown in the query response.

    Showing sources is critical for RAG — it lets users verify
    the answer came from real content, not LLM hallucination.
    """
    chunk_index: int
    text: str
    document_id: str
    filename: str
    score: float | None = Field(
        default=None,
        description="Cosine similarity to the question (1 = identical meaning)",
    )
    rerank_score: float | None = Field(
        default=None,
        description=(
            "Cross-encoder relevance (raw logit, higher = more relevant). "
            "Null when reranking was not applied."
        ),
    )


class QueryResponse(BaseModel):
    """
    Full response from POST /query.

    Includes the answer AND the source chunks that produced it.
    This transparency is what makes RAG trustworthy vs. a black-box LLM.
    """
    query_id: str
    question: str
    answer: str
    sources: list[SourceChunk]        # The chunks the LLM used to answer
    chunks_retrieved: int
    response_time_seconds: float
    model_used: str                   # e.g. "openai/gpt-oss-120b"
    reranking_applied: bool = False   # True when a cross-encoder picked the sources


# ── Error ─────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    """
    Standard error shape returned by all error handlers.

    Consistent error responses mean the frontend/client always knows
    exactly where to find the error message — no guessing the shape.
    """
    error: str
    detail: str | None = None

# ── History & analytics ───────────────────────────────────────────────────────

class QueryHistoryItem(BaseModel):
    """One past question and its answer, as it was shown at the time."""
    query_id: str
    question: str
    answer: str
    sources: list[SourceChunk] = Field(
        default_factory=list,
        description="Sources shown with the answer (empty for queries logged before history existed)",
    )
    document_ids: list[str] | None = Field(
        default=None, description="Documents the question was scoped to; null means all documents"
    )
    chunks_retrieved: int
    response_time_seconds: float | None
    model_used: str | None
    reranking_applied: bool | None
    created_at: datetime


class QueryHistoryList(BaseModel):
    """A page of the caller's own history, newest first."""
    total: int
    items: list[QueryHistoryItem]


class DailyQueries(BaseModel):
    date: date
    queries: int


class TopDocument(BaseModel):
    document_id: str
    filename: str
    citations: int = Field(description="How many answers used this document as a source")


class AnalyticsResponse(BaseModel):
    """
    Usage across the whole service. Aggregates only — no question text —
    so this is safe to expose without authentication.
    """
    documents: int
    chunks: int
    queries: int
    queries_last_7_days: int
    avg_response_time_seconds: float | None
    p95_response_time_seconds: float | None
    not_found_rate: float | None = Field(
        description="Share of answers that said the documents did not contain an answer (0-1)"
    )
    reranked_rate: float | None = Field(
        description="Share of logged answers whose sources were reranked (0-1)"
    )
    top_documents: list[TopDocument]
    queries_per_day: list[DailyQueries] = Field(description="Last 7 days, oldest first, UTC")
