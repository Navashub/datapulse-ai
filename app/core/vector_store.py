"""
vector_store.py — pgvector interface for storing and retrieving vectors.

Chunk embeddings live in PostgreSQL itself (the `document_chunks` table,
using the pgvector extension), right next to the document metadata.

Why pgvector instead of a file-based vector store (LanceDB / ChromaDB)?
  - Durable: serverless hosts (FastAPI Cloud, Render free tier) have
    ephemeral disks, so file-based vectors vanish on every restart.
  - One database: metadata and vectors share a transaction, so a document
    can never exist without its vectors (or vice versa).
  - Cascading deletes: removing a document removes its chunks via
    ON DELETE CASCADE — no orphaned vectors.
  - Fast: an HNSW index with cosine distance keeps search sub-linear.

HOW IT FITS IN THE RAG PIPELINE:
  Ingest:  chunk → embed → INSERT into document_chunks
  Query:   embed question → ORDER BY embedding <=> query LIMIT k
                                                      ↓
                                           send to LLM as context
"""

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import DocumentChunk

logger = logging.getLogger(__name__)


def store_chunks(
    db: Session,
    *,
    chunks: list[str],
    embeddings: list[list[float]],
    document_id: str,
    filename: str,
) -> int:
    """
    Stage text chunks and their embeddings for insertion.

    Rows are added to the session but NOT committed: the caller commits
    them together with the parent Document row, so ingestion is atomic.

    Args:
        db:          SQLAlchemy session.
        chunks:      List of text strings from chunker.py.
        embeddings:  List of vectors from embeddings.py (same order).
        document_id: UUID of the parent Document.
        filename:    Original filename for display in responses.

    Returns:
        Number of chunks staged.

    Raises:
        ValueError: If chunks and embeddings have different lengths.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings"
        )

    db.add_all(
        DocumentChunk(
            id=f"{document_id}::chunk_{i}",
            document_id=document_id,
            filename=filename,
            chunk_index=i,
            text=chunk,
            embedding=embedding,
        )
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    )

    logger.info(f"Staged {len(chunks)} chunks for document {document_id}")
    return len(chunks)


def search_similar_chunks(
    db: Session,
    *,
    query_embedding: list[float],
    top_k: int = 4,
    document_ids: list[str] | None = None,
) -> list[dict]:
    """
    Find the top-K chunks closest in meaning to a query vector.

    This is the RETRIEVAL step in RAG. Uses pgvector's cosine distance
    operator (<=>), served by the HNSW index on document_chunks.embedding.

    Args:
        db:              SQLAlchemy session.
        query_embedding: The embedded question vector.
        top_k:           How many chunks to return.
        document_ids:    If set, only search chunks of these documents.

    Returns:
        List of dicts with keys: text, document_id, filename,
        chunk_index, distance (0 = identical, 2 = opposite).
    """
    distance = DocumentChunk.embedding.cosine_distance(query_embedding).label("distance")

    stmt = select(
        DocumentChunk.text,
        DocumentChunk.document_id,
        DocumentChunk.filename,
        DocumentChunk.chunk_index,
        distance,
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    stmt = stmt.order_by(distance).limit(top_k)

    chunks_out = [
        {
            "text":        row.text,
            "document_id": row.document_id,
            "filename":    row.filename,
            "chunk_index": row.chunk_index,
            "distance":    round(float(row.distance), 4),
        }
        for row in db.execute(stmt)
    ]

    logger.info(
        f"pgvector search returned {len(chunks_out)} chunks "
        f"(top_k={top_k}, scoped_to={len(document_ids) if document_ids else 'all'} docs)"
    )
    return chunks_out
