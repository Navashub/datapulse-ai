"""
queries.py — Your question history.

  GET    /queries             your recent questions, newest first
  GET    /queries/{query_id}  one past question with its answer and sources
  DELETE /queries             forget your history

"Your" means the X-Client-Id header (see app/api/deps.py). Another client's
query returns 404, the same as one that doesn't exist, so ids can't be probed.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import required_client_id
from app.db import crud
from app.db.database import get_db
from app.db.models import QueryHistory
from app.schemas.schemas import QueryHistoryItem, QueryHistoryList

router = APIRouter()


def to_item(row: QueryHistory) -> QueryHistoryItem:
    return QueryHistoryItem(
        query_id=row.id,
        question=row.question,
        answer=row.answer,
        sources=row.sources or [],
        document_ids=row.document_ids,
        chunks_retrieved=row.chunks_retrieved,
        response_time_seconds=row.response_time_seconds,
        model_used=row.model_used,
        reranking_applied=row.reranking_applied,
        created_at=row.created_at,
    )


@router.get("/queries", response_model=QueryHistoryList, summary="Your recent questions")
def list_queries(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    client_id: str = Depends(required_client_id),
    db: Session = Depends(get_db),
) -> QueryHistoryList:
    total, rows = crud.list_client_queries(db, client_id, limit=limit, offset=offset)
    return QueryHistoryList(total=total, items=[to_item(r) for r in rows])


@router.get("/queries/{query_id}", response_model=QueryHistoryItem, summary="One past question")
def get_query(
    query_id: str,
    client_id: str = Depends(required_client_id),
    db: Session = Depends(get_db),
) -> QueryHistoryItem:
    row = crud.get_client_query(db, client_id, query_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query not found.")
    return to_item(row)


@router.delete("/queries", status_code=status.HTTP_204_NO_CONTENT, summary="Forget your history")
def clear_queries(
    client_id: str = Depends(required_client_id),
    db: Session = Depends(get_db),
) -> None:
    crud.delete_client_queries(db, client_id)
