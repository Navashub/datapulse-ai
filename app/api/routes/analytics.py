"""
analytics.py — GET /analytics: how the service is being used.

Aggregates only (counts, timings, which documents answer questions), never
question text. The documents it names are limited to those the caller can see.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import optional_client_id
from app.db import crud
from app.db.database import get_db
from app.schemas.schemas import AnalyticsResponse

router = APIRouter()


@router.get("/analytics", response_model=AnalyticsResponse, summary="Usage analytics")
def analytics(
    db: Session = Depends(get_db),
    client_id: str | None = Depends(optional_client_id),
) -> AnalyticsResponse:
    """
    Documents and chunks stored, questions asked (all time and the last 7
    days, per day), average and p95 response time, how often the documents
    had no answer, how often reranking ran, and the documents that most
    often supply the sources for answers.
    """
    return AnalyticsResponse(**crud.get_analytics(db, client_id))
