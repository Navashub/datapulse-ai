"""
models.py — SQLAlchemy ORM models for DataPulse AI.

These classes define the shape of our PostgreSQL tables.
SQLAlchemy reads these at startup and Alembic uses them to
generate migration files — so the database schema always
stays in sync with what the code expects.

Four tables:
  - Document       : metadata about every file we ingest
  - DocumentChunk  : text chunks + their embeddings (pgvector)
  - IngestJob      : progress of each upload processed in the background
  - QueryHistory   : a log of every question asked + the answer given
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Text,
    Integer,
    Float,
    DateTime,
    ForeignKey,
    Index,
    Boolean,
    false,
    func,
)
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """
    Base class that all ORM models inherit from.

    DeclarativeBase (SQLAlchemy 2.0 style) gives us:
      - The metadata registry that Alembic reads for migrations
      - The __tablename__ convention
      - Type-safe mapped_column() support
    """
    pass


class Document(Base):
    """
    Represents a document that has been ingested into DataPulse AI.

    When a user uploads a file (text or PDF), we:
      1. Store the file's metadata here in PostgreSQL
      2. Split the text into chunks and store their vectors in
         document_chunks (pgvector), linked back here by document_id
    """

    __tablename__ = "documents"

    # UUID primary key — better than auto-increment integers for APIs
    # because IDs are unpredictable (no enumeration attacks) and can be
    # generated client-side without a database round-trip.
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    # Original filename as uploaded — shown back to users in /documents
    filename: Mapped[str] = mapped_column(String(255), nullable=False)

    # "text" or "pdf" — lets us handle display and processing differently
    file_type: Mapped[str] = mapped_column(String(10), nullable=False)

    # How many characters the full extracted text contains.
    # Useful for understanding document size at a glance.
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # How many chunks we split this document into.
    # Stored so we can show "ingested 12 chunks" in the API response.
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Where this document's vectors live (currently always "pgvector").
    # Kept so per-user or per-project vector stores can be added later.
    vector_store: Mapped[str] = mapped_column(String(255), nullable=False)

    # The anonymous browser id (X-Client-Id) that uploaded this document.
    # Only that visitor can see, query or delete it.
    client_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    # Samples are visible to everyone and can't be deleted through the API.
    # A row with no owner that isn't a sample is visible to nobody.
    is_sample: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())

    # Timestamp set automatically by the database when the row is created.
    # We use func.now() so the DB sets it — not the application — which
    # avoids timezone inconsistencies across machines.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # One document can have many queries made against it.
    # back_populates keeps both sides of the relationship in sync.
    queries: Mapped[list["QueryHistory"]] = relationship(
        "QueryHistory",
        back_populates="document",
        cascade="all, delete-orphan",  # deleting a document deletes its query history too
    )

    # One document has many embedded chunks. passive_deletes lets the
    # database's ON DELETE CASCADE remove them without loading them first.
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id!r} filename={self.filename!r} chunks={self.chunk_count}>"


EMBEDDING_DIMENSION = 384  # BAAI/bge-small-en-v1.5 — see app/core/embeddings.py


class DocumentChunk(Base):
    """
    One chunk of a document's text, plus its embedding vector.

    This is the vector store: retrieval is an ORDER BY on cosine distance
    between `embedding` and the question's embedding, over the documents the visitor can see.
    """

    __tablename__ = "document_chunks"

    # "<document_id>::chunk_<index>" — readable and unique
    id: Mapped[str] = mapped_column(String(80), primary_key=True)

    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSION), nullable=False)

    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    def __repr__(self) -> str:
        return f"<DocumentChunk id={self.id!r}>"


class IngestJob(Base):
    """
    Tracks one upload while it is processed in the background.

    POST /ingest creates a job and returns immediately; a background task
    moves it through extracting → chunking → embedding → storing, updating
    `updated_at` as a heartbeat. Clients poll GET /ingest/{job_id}.
    """

    __tablename__ = "ingest_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(10), nullable=False)

    # Who uploaded it: passed on to the document, and only they can poll the job
    client_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # queued | processing | done | failed
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued", index=True)
    # extracting | chunking | embedding | storing (while processing)
    stage: Mapped[str | None] = mapped_column(String(20), nullable=True)

    chunks_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunks_done: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Set when the job succeeds; cleared if the document is later deleted
    document_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="SET NULL"), nullable=True
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<IngestJob id={self.id!r} status={self.status!r}>"


class QueryHistory(Base):
    """
    Logs every question asked through the /query endpoint.

    Storing query history lets us:
      - Show users what has been asked before
      - Debug RAG pipeline quality (compare question vs answer)
      - Eventually build analytics on popular topics
    """

    __tablename__ = "query_history"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    # The exact question the user asked
    question: Mapped[str] = mapped_column(Text, nullable=False)

    # The answer the LLM generated — stored as Text (unlimited length)
    answer: Mapped[str] = mapped_column(Text, nullable=False)

    # Optional: which document this query was scoped to.
    # NULL means the query searched across ALL ingested documents.
    document_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
    )

    # How many chunks were retrieved and sent to the LLM.
    # Useful for debugging — if chunks_retrieved is 0, the answer is a hallucination.
    chunks_retrieved: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # How long the full RAG pipeline took in seconds.
    # Latency tracking is the first step toward performance optimisation.
    response_time_seconds: Mapped[float] = mapped_column(Float, nullable=True)

    # Anonymous browser id (X-Client-Id header). Until accounts exist, this
    # is what scopes "your history": each browser only sees its own questions.
    client_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    # Every document the question was scoped to (NULL = all documents).
    # document_id above only holds a single-document scope.
    document_ids: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)

    # The sources shown with the answer, as SourceChunk dicts, so a past
    # answer can be shown again exactly as it was, citations included.
    sources: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)

    model_used: Mapped[str | None] = mapped_column(String(100), nullable=True)
    reranking_applied: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # Auto-set timestamp on insert
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    # Many-to-one: each query belongs to at most one document
    document: Mapped["Document | None"] = relationship(
        "Document",
        back_populates="queries",
    )

    def __repr__(self) -> str:
        return f"<QueryHistory id={self.id!r} question={self.question[:40]!r}>"