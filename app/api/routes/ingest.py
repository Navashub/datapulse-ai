"""
ingest.py — Document upload endpoints.

  POST /ingest            validate the upload, queue a background job, return 202
  GET  /ingest/{job_id}   poll the job until it is "done" or "failed"

Validation (file type, empty file, size limit) happens before the job is
created, so bad uploads fail fast with 400/413. Extraction, chunking,
embedding and storage run in app/core/ingestion.py.

This is the WRITE side of DataPulse AI.
Nothing can be queried until something is ingested.
"""

import logging

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import required_client_id
from app.core.ingestion import job_progress, mark_if_stale, run_ingest_job
from app.db.crud import create_ingest_job, get_ingest_job
from app.db.database import get_db
from app.db.models import IngestJob
from app.schemas.schemas import IngestJobResponse

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

FILE_TYPES = {".txt": "text", ".md": "markdown", ".pdf": "pdf"}


def to_response(job: IngestJob) -> IngestJobResponse:
    return IngestJobResponse(
        job_id=job.id,
        filename=job.filename,
        file_type=job.file_type,
        status=job.status,
        stage=job.stage,
        progress=job_progress(job),
        chunks_total=job.chunks_total,
        chunks_done=job.chunks_done,
        document_id=job.document_id,
        error=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.post(
    "/ingest",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document",
    description=(
        "Upload a .txt, .md or .pdf file (max 10 MB). Returns 202 with a job "
        "at once; poll GET /ingest/{job_id} until it is done."
    ),
)
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="A .txt, .md or .pdf file"),
    db: Session = Depends(get_db),
    client_id: str = Depends(required_client_id),
) -> IngestJobResponse:
    """
    Validate an upload and queue it for background processing.

    The client id is required: it decides who can see the document.

    Raises:
        400: Unsupported file type or empty file.
        413: File exceeds the size limit.
    """
    filename = file.filename or "unknown"
    logger.info(f"Ingest request received: {filename}")

    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    file_type = FILE_TYPES.get(extension)
    if file_type is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: '{filename}'. Only .txt, .md, and .pdf files are accepted.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="File too large. Maximum size is 10 MB.",
        )

    job = create_ingest_job(db, filename=filename, file_type=file_type, client_id=client_id)
    # Runs after the response is sent, in a worker thread (run_ingest_job is sync)
    background_tasks.add_task(run_ingest_job, job.id, content, filename, file_type)
    logger.info(f"Ingest job {job.id} queued for {filename}")
    return to_response(job)


@router.get(
    "/ingest/{job_id}",
    response_model=IngestJobResponse,
    summary="Get upload status",
    description="Poll this until status is 'done' (document_id is set) or 'failed' (error explains why).",
)
async def get_ingest_status(
    job_id: str,
    db: Session = Depends(get_db),
    client_id: str = Depends(required_client_id),
) -> IngestJobResponse:
    job = get_ingest_job(db, job_id, client_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No upload job with id '{job_id}'")
    return to_response(mark_if_stale(db, job))
