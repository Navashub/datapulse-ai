"""
crud.py — Create, Read, Update, Delete operations for PostgreSQL.

All database interactions live here — routes never write raw SQL or
call SQLAlchemy directly. This separation means:
  - Routes stay thin and readable
  - DB logic is testable in isolation
  - Swapping the database later only requires changes in this file
"""

import logging
from sqlalchemy.orm import Session
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import Integer, bindparam, cast, delete, desc, func, or_, select, text

from app.db.models import Document, DocumentChunk, IngestJob, QueryHistory

logger = logging.getLogger(__name__)


# ── Document Operations ───────────────────────────────────────────────────────

def _visible_to(client_id: str | None):
    """
    The one rule for who can see a document: samples, plus your own uploads.

    Every read of documents goes through this. Without a client id only
    samples match, never rows whose owner is NULL.
    """
    if client_id is None:
        return Document.is_sample.is_(True)
    return or_(Document.is_sample.is_(True), Document.client_id == client_id)


def create_document(
    db: Session,
    *,
    doc_id: str,
    filename: str,
    file_type: str,
    char_count: int,
    chunk_count: int,
    vector_store: str,
    client_id: str,
) -> Document:
    """
    Insert a new Document record into PostgreSQL.

    We use keyword-only arguments (the * forces this) to prevent
    accidental argument ordering bugs — with 6 similar parameters,
    positional args are a silent bug waiting to happen.

    Returns the newly created Document ORM object.
    """
    document = Document(
        id=doc_id,
        filename=filename,
        file_type=file_type,
        char_count=char_count,
        chunk_count=chunk_count,
        vector_store=vector_store,
        client_id=client_id,
    )
    db.add(document)
    db.commit()
    db.refresh(document)  # Reload from DB to populate server-set fields (created_at)

    logger.info(f"Document created: id={doc_id}, filename={filename}, chunks={chunk_count}")
    return document


def get_document_by_id(db: Session, doc_id: str, client_id: str | None) -> Document | None:
    """
    Fetch a single document by its UUID, if this client may see it.

    Someone else's document gives None, exactly like one that doesn't exist,
    so a 404 never reveals that an ID is real.
    """
    return db.scalar(select(Document).where(Document.id == doc_id, _visible_to(client_id)))


def visible_document_ids(
    db: Session, client_id: str | None, requested: list[str] | None = None
) -> list[str]:
    """
    IDs a question may search: the requested ones this client can see, or
    everything they can see when none are requested.
    """
    stmt = select(Document.id).where(_visible_to(client_id))
    if requested is not None:
        stmt = stmt.where(Document.id.in_(requested))
    return list(db.scalars(stmt))


def get_all_documents(db: Session, client_id: str | None, limit: int = 100) -> list[Document]:
    """
    Return this client's documents and the samples, ordered newest first.

    limit=100 is a safety cap — without it, a large database would
    return thousands of rows and potentially crash the API response.
    """
    return (
        db.query(Document)
        .filter(_visible_to(client_id))
        .order_by(desc(Document.created_at))
        .limit(limit)
        .all()
    )


def delete_document(db: Session, document: Document) -> None:
    """
    Delete a document. The caller has already checked who owns it.

    The cascade="all, delete-orphan" on the relationship means
    related QueryHistory rows are automatically deleted too.
    """
    doc_id = document.id
    db.delete(document)
    db.commit()
    logger.info(f"Document deleted: id={doc_id}")


# ── IngestJob Operations ──────────────────────────────────────────────────────

def create_ingest_job(db: Session, *, filename: str, file_type: str, client_id: str) -> IngestJob:
    """Record a new upload as a queued background job."""
    job = IngestJob(filename=filename, file_type=file_type, status="queued", client_id=client_id)
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_ingest_job(db: Session, job_id: str, client_id: str) -> IngestJob | None:
    """Fetch an ingest job by ID, only if this client started it."""
    return db.scalar(select(IngestJob).where(IngestJob.id == job_id, IngestJob.client_id == client_id))


# ── QueryHistory Operations ───────────────────────────────────────────────────

def create_query_history(
    db: Session,
    *,
    query_id: str,
    question: str,
    answer: str,
    document_id: str | None,
    chunks_retrieved: int,
    response_time_seconds: float,
    document_ids: list[str] | None = None,
    sources: list[dict] | None = None,
    model_used: str | None = None,
    reranking_applied: bool | None = None,
    client_id: str | None = None,
) -> QueryHistory:
    """
    Log a completed RAG query to the database.

    Every successful /query call should produce one QueryHistory row.
    This gives us a full audit trail of what was asked and answered.
    """
    entry = QueryHistory(
        id=query_id,
        question=question,
        answer=answer,
        document_id=document_id,
        chunks_retrieved=chunks_retrieved,
        response_time_seconds=round(response_time_seconds, 3),
        document_ids=document_ids,
        sources=sources,
        model_used=model_used,
        reranking_applied=reranking_applied,
        client_id=client_id,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)

    logger.info(
        f"Query logged: id={query_id}, chunks={chunks_retrieved}, "
        f"time={response_time_seconds:.2f}s"
    )
    return entry


def get_recent_queries(db: Session, limit: int = 20) -> list[QueryHistory]:
    """
    Return the most recent queries, newest first.

    Useful for a dashboard or debugging view.
    Default limit of 20 keeps responses snappy.
    """
    return (
        db.query(QueryHistory)
        .order_by(desc(QueryHistory.created_at))
        .limit(limit)
        .all()
    )

def list_client_queries(
    db: Session, client_id: str, *, limit: int = 20, offset: int = 0
) -> tuple[int, list[QueryHistory]]:
    """One page of a client's own history, newest first, with the total count."""
    scope = QueryHistory.client_id == client_id
    total = db.scalar(select(func.count()).select_from(QueryHistory).where(scope)) or 0
    rows = db.scalars(
        select(QueryHistory)
        .where(scope)
        .order_by(desc(QueryHistory.created_at))
        .limit(limit)
        .offset(offset)
    ).all()
    return total, list(rows)


def get_client_query(db: Session, client_id: str, query_id: str) -> QueryHistory | None:
    """A single query, only if it belongs to this client."""
    return db.scalar(
        select(QueryHistory).where(QueryHistory.id == query_id, QueryHistory.client_id == client_id)
    )


def delete_client_queries(db: Session, client_id: str) -> int:
    """Forget a client's history. Returns how many rows were removed."""
    result = db.execute(delete(QueryHistory).where(QueryHistory.client_id == client_id))
    db.commit()
    return result.rowcount or 0


def fill_daily_counts(counts: dict[date, int], today: date, days: int = 7) -> list[dict]:
    """Turn sparse {day: count} into one entry per day, oldest first, zeros included."""
    start = today - timedelta(days=days - 1)
    return [
        {"date": start + timedelta(days=i), "queries": counts.get(start + timedelta(days=i), 0)}
        for i in range(days)
    ]


# Answers containing this phrase count as "not found" in analytics
NOT_FOUND_PHRASE = "could not find a clear answer"


def get_analytics(db: Session, client_id: str | None = None, *, days: int = 7, top: int = 5) -> dict:
    """
    Service-wide usage numbers, computed in Postgres.

    Aggregates only, no question text, so it is safe to show publicly.
    Filenames can be private too: top_documents names only the documents
    this client can see.
    """
    today = datetime.now(timezone.utc).date()
    since = datetime.combine(today - timedelta(days=days - 1), datetime.min.time(), tzinfo=timezone.utc)

    documents = db.scalar(select(func.count()).select_from(Document)) or 0
    chunks = db.scalar(select(func.count()).select_from(DocumentChunk)) or 0

    q = QueryHistory
    totals = db.execute(
        select(
            func.count(),
            func.count().filter(q.created_at >= since),
            func.avg(q.response_time_seconds),
            func.percentile_cont(0.95).within_group(q.response_time_seconds),
            func.avg(cast(q.answer.ilike(f"%{NOT_FOUND_PHRASE}%"), Integer)),
            func.avg(cast(q.reranking_applied, Integer)),  # NULLs (older rows) are skipped
        )
    ).one()
    queries, recent, avg_time, p95_time, not_found, reranked = totals

    day = func.date(func.timezone("UTC", q.created_at))
    per_day = dict(db.execute(select(day, func.count()).where(q.created_at >= since).group_by(day)).all())

    # A document "answered" a question when it appears among that answer's
    # sources. Counted once per question, and only for documents that still exist.
    top_rows = db.execute(
        text(
            """
            SELECT d.id, d.filename, COUNT(DISTINCT qh.id) AS citations
            FROM query_history qh
            CROSS JOIN LATERAL jsonb_array_elements(qh.sources) AS src
            JOIN documents d ON d.id = src->>'document_id'
            WHERE qh.sources IS NOT NULL AND d.id IN :visible
            GROUP BY d.id, d.filename
            ORDER BY citations DESC, d.filename
            LIMIT :top
            """
        ).bindparams(bindparam("visible", expanding=True)),
        {"top": top, "visible": visible_document_ids(db, client_id)},
    ).all()

    def _round(value, places=3):
        return round(float(value), places) if value is not None else None

    return {
        "documents": documents,
        "chunks": chunks,
        "queries": queries,
        "queries_last_7_days": recent,
        "avg_response_time_seconds": _round(avg_time),
        "p95_response_time_seconds": _round(p95_time),
        "not_found_rate": _round(not_found),
        "reranked_rate": _round(reranked),
        "top_documents": [
            {"document_id": r.id, "filename": r.filename, "citations": r.citations} for r in top_rows
        ],
        "queries_per_day": fill_daily_counts(per_day, today, days),
    }
