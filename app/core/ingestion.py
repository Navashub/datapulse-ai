"""
ingestion.py — Background document ingestion.

POST /ingest validates the upload, records an IngestJob and returns at once.
The work happens here, in a FastAPI background task:

    queued → processing (extracting → chunking → embedding → storing) → done
                                                                    ↘ failed

Design notes:
  - One job embeds at a time per server process (a lock). Embedding is
    CPU- and memory-bound, and the hosted instance has a fraction of a CPU
    and 500 MB of RAM, so running two at once would only slow both down
    and risk running out of memory.
  - Every progress update also bumps `updated_at`, which acts as a
    heartbeat. If a server restarts mid-job the heartbeat stops, and the
    job is reported as failed instead of hanging forever (see mark_if_stale).
  - The document and all its chunks are written in one transaction at the
    end, so a failed job never leaves a half-ingested document behind.
"""

import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.chunker import chunk_document, extract_text_from_file
from app.core.embeddings import embed_batch
from app.core.vector_store import store_chunks
from app.db.crud import create_document
from app.db.database import SessionLocal
from app.db.models import IngestJob

logger = logging.getLogger(__name__)

# Only one job is processed at a time per process (see module docstring).
_PROCESS_LOCK = threading.Lock()

# While waiting for the lock, refresh the heartbeat this often (seconds).
_WAIT_HEARTBEAT_SECONDS = 15

# A queued/processing job with no heartbeat for this long is considered lost.
STALE_AFTER = timedelta(minutes=5)

ACTIVE_STATUSES = ("queued", "processing")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _update(db: Session, job: IngestJob, **fields) -> None:
    """Set fields on the job, bump the heartbeat and commit."""
    for key, value in fields.items():
        setattr(job, key, value)
    job.updated_at = _now()
    db.commit()


def run_ingest_job(job_id: str, content: bytes, filename: str, file_type: str) -> None:
    """
    Process one upload end to end. Runs in a background thread.

    Never raises: any failure is recorded on the job as status="failed"
    with a message the client can show.
    """
    db = SessionLocal()
    try:
        job = db.get(IngestJob, job_id)
        if job is None:
            logger.error(f"Ingest job {job_id} not found; skipping")
            return

        # Wait for our turn, keeping the heartbeat alive so the job
        # is not mistaken for a lost one while it sits in the queue.
        while not _PROCESS_LOCK.acquire(timeout=_WAIT_HEARTBEAT_SECONDS):
            _update(db, job)
        try:
            _process(db, job, content, filename, file_type)
        finally:
            _PROCESS_LOCK.release()

    except Exception as e:  # noqa: BLE001 — every failure must land on the job
        db.rollback()
        message = str(e) if isinstance(e, ValueError) else "Processing failed unexpectedly. Please try again."
        if not isinstance(e, ValueError):
            logger.exception(f"Ingest job {job_id} crashed")
        job = db.get(IngestJob, job_id)
        if job is not None:
            _update(db, job, status="failed", stage=None, error_message=message, completed_at=_now())
        logger.warning(f"Ingest job {job_id} failed: {message}")
    finally:
        db.close()


def _process(db: Session, job: IngestJob, content: bytes, filename: str, file_type: str) -> None:
    settings = get_settings()
    logger.info(f"Ingest job {job.id} started: {filename}")

    _update(db, job, status="processing", stage="extracting")
    text = extract_text_from_file(content, file_type)  # ValueError on unreadable files
    logger.info(f"Extracted {len(text):,} characters from {filename}")

    _update(db, job, stage="chunking")
    chunks = chunk_document(
        text,
        file_type=file_type,
        filename=filename,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        strategy=settings.chunking_strategy,
    )
    if not chunks:
        raise ValueError("No text could be extracted from this file. It may be empty or scanned images only.")
    logger.info(f"Split {filename} into {len(chunks)} chunks")

    _update(db, job, stage="embedding", chunks_total=len(chunks), chunks_done=0)
    embeddings = embed_batch(chunks, on_progress=lambda n: _update(db, job, chunks_done=n))

    _update(db, job, stage="storing")
    document_id = str(uuid.uuid4())
    store_chunks(db, chunks=chunks, embeddings=embeddings, document_id=document_id, filename=filename)
    create_document(  # commits the document and all its chunks together
        db,
        doc_id=document_id,
        filename=filename,
        file_type=file_type,
        char_count=len(text),
        chunk_count=len(chunks),
        vector_store="pgvector",
        client_id=job.client_id,
    )

    _update(db, job, status="done", stage=None, document_id=document_id, completed_at=_now())
    logger.info(f"Ingest job {job.id} done: doc_id={document_id}, chunks={len(chunks)}")


def mark_if_stale(db: Session, job: IngestJob) -> IngestJob:
    """
    Fail a queued/processing job whose heartbeat stopped (e.g. the server
    restarted mid-job), so clients get an answer instead of waiting forever.
    """
    if job.status in ACTIVE_STATUSES and job.updated_at < _now() - STALE_AFTER:
        _update(
            db,
            job,
            status="failed",
            stage=None,
            error_message="Processing was interrupted because the server restarted. Please upload the file again.",
            completed_at=_now(),
        )
    return job


def job_progress(job: IngestJob) -> float:
    """Overall progress from 0 to 1, weighting embedding as most of the work."""
    if job.status == "done":
        return 1.0
    if job.status != "processing":
        return 0.0
    if job.stage == "extracting":
        return 0.03
    if job.stage == "chunking":
        return 0.08
    if job.stage == "embedding" and job.chunks_total:
        return round(0.1 + 0.85 * job.chunks_done / job.chunks_total, 3)
    if job.stage == "storing":
        return 0.97
    return 0.1
