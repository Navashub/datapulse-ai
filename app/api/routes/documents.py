"""
documents.py — GET /documents endpoint.

Lists the documents a visitor can use: their own uploads plus the shared
samples. Nobody can see, query or delete another visitor's documents.
Simple but important — users need to know what's in the system
before they can query it intelligently.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import optional_client_id, required_client_id
from app.db.crud import get_all_documents, get_document_by_id, delete_document
from app.db.database import get_db
from app.schemas.schemas import DocumentListResponse, DocumentResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List your documents",
    description="Returns metadata for the documents you uploaded (matched by `X-Client-Id`) and the shared samples.",
)
async def list_documents(
    db: Session = Depends(get_db),
    client_id: str | None = Depends(optional_client_id),
) -> DocumentListResponse:
    """
    Return this client's documents and the samples, most recent first.

    Does NOT return the document text — only metadata.
    This keeps the response fast even with hundreds of documents.

    Args:
        db: PostgreSQL session.

    Returns:
        DocumentListResponse with total count and list of documents.
    """
    documents = get_all_documents(db, client_id)

    logger.info(f"Listed {len(documents)} documents")

    return DocumentListResponse(
        total=len(documents),
        documents=[DocumentResponse.model_validate(doc) for doc in documents],
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    summary="Get a single document by ID",
    description="Returns metadata for a specific ingested document.",
)
async def get_document(
    document_id: str,
    db: Session = Depends(get_db),
    client_id: str | None = Depends(optional_client_id),
) -> DocumentResponse:
    """
    Fetch a single document's metadata by its UUID.

    Useful for confirming a specific document was ingested correctly,
    or for getting the document_id to scope a /query call.

    Args:
        document_id: The UUID of the document to fetch.
        db:          PostgreSQL session.

    Returns:
        DocumentResponse for the matching document.

    Raises:
        404: No document found with the given ID.
    """
    document = get_document_by_id(db, document_id, client_id)

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document found with id '{document_id}'",
        )

    return DocumentResponse.model_validate(document)


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
    description="Removes a document, its vector chunks and its query history.",
)
async def remove_document(
    document_id: str,
    db: Session = Depends(get_db),
    client_id: str = Depends(required_client_id),
) -> None:
    """
    Delete one of your documents and ALL its associated data.

    This removes, in one transaction:
      - The Document row
      - All its DocumentChunk rows (vectors) — ON DELETE CASCADE
      - All QueryHistory rows linked to this document (ORM cascade)

    Because vectors and metadata share one PostgreSQL database, there is
    no window where one is deleted and the other is orphaned.

    Args:
        document_id: UUID of the document to delete.
        db:          PostgreSQL session.

    Raises:
        404: No document of yours has that ID.
        403: It is a shared sample.
    """
    document = get_document_by_id(db, document_id, client_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document found with id '{document_id}'",
        )

    if document.is_sample:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This is a shared sample document, so it can't be deleted.",
        )

    delete_document(db, document)

    logger.info(f"Document fully deleted: {document_id}")
    # 204 No Content — return nothing on successful delete