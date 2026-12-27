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
  - Private: a search is limited to the documents the visitor can see.

HOW IT FITS IN THE RAG PIPELINE:
  Ingest:  chunk → embed → INSERT into document_chunks
  Query:   embed question → ORDER BY embedding <=> query LIMIT k
                                                      ↓
                                           send to LLM as context
"""

import logging
import re

from sqlalchemy import func, literal_column, select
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
    document_ids: list[str],
    top_k: int = 4,
) -> list[dict]:
    """
    Find the top-K chunks closest in meaning to a query vector.

    This is the RETRIEVAL step in RAG, using pgvector's cosine distance (<=>).

    The search is exact over the allowed documents. The HNSW index would pick
    the nearest ~40 chunks across every visitor's library first and filter
    afterwards, so a small library could come back empty. One visitor's
    documents are few enough that scanning them all is fast.

    Args:
        db:              SQLAlchemy session.
        query_embedding: The embedded question vector.
        top_k:           How many chunks to return.
        document_ids:    Only chunks of these documents are searched. Required, and
                         an empty list finds nothing, so a caller can't search
                         other people's documents by leaving it out.

    Returns:
        List of dicts with keys: text, document_id, filename,
        chunk_index, distance (0 = identical, 2 = opposite).
    """
    # "+ 0" keeps the planner from using the HNSW index (see above)
    distance = (DocumentChunk.embedding.cosine_distance(query_embedding) + 0).label("distance")

    stmt = select(
        DocumentChunk.text,
        DocumentChunk.document_id,
        DocumentChunk.filename,
        DocumentChunk.chunk_index,
        distance,
    ).where(DocumentChunk.document_id.in_(document_ids))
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
        f"(top_k={top_k}, scoped_to={len(document_ids)} docs)"
    )
    return chunks_out


# ── Keyword search (the "hybrid" half) ────────────────────────────────────────
#
# WHY BOTH?
#   Vector search matches meaning, which is great for paraphrases but weak on
#   exact terms. Ask "How much annual leave do employees get?" against a
#   library holding a 276-chunk legal PDF and one short handbook, and the
#   twelve nearest vectors are all legal clauses about directors and
#   "annual general meetings": the handbook's "Annual leave: 21 days" line
#   never makes the shortlist. Postgres full-text search finds it on the
#   words alone. Running both and fusing the lists recovers what either
#   one misses; the reranker then picks the best of the combined set.

# Must match the expression of the GIN index (migration e5b1c9d3f7a4)
# exactly, or Postgres can't use the index.
_FTS_CONFIG = literal_column("'english'::regconfig")
_MAX_QUERY_TERMS = 32


def keyword_tsquery(question: str) -> str | None:
    """
    Turn a question into an OR tsquery: "annual | leave | employees ...".

    Only letters and digits survive, so user input can never inject
    tsquery operators. Stop words ("how", "the") are dropped by Postgres.
    OR (not AND) because a chunk rarely contains every word of a question;
    ts_rank_cd still ranks chunks matching more of the words higher.
    """
    words = dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 1)
    terms = list(words)[:_MAX_QUERY_TERMS]
    return " | ".join(terms) if terms else None


def search_keyword_chunks(
    db: Session,
    *,
    question: str,
    query_embedding: list[float],
    document_ids: list[str],
    top_k: int = 6,
) -> list[dict]:
    """
    Full-text search over chunk text, best matches first.

    Returns the same dict shape as search_similar_chunks (including the
    cosine distance, so the source still shows its similarity score).
    """
    tsquery = keyword_tsquery(question)
    if tsquery is None:
        return []

    document = func.to_tsvector(_FTS_CONFIG, DocumentChunk.text)
    query = func.to_tsquery(_FTS_CONFIG, tsquery)
    # Normalisation 32 scales the rank into 0-1 (rank / (rank + 1))
    rank = func.ts_rank_cd(document, query, 32).label("rank")
    distance = DocumentChunk.embedding.cosine_distance(query_embedding).label("distance")

    stmt = (
        select(
            DocumentChunk.text,
            DocumentChunk.document_id,
            DocumentChunk.filename,
            DocumentChunk.chunk_index,
            distance,
            rank,
        )
        .where(document.op("@@")(query), DocumentChunk.document_id.in_(document_ids))
    )
    stmt = stmt.order_by(rank.desc()).limit(top_k)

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
    logger.info(f"Keyword search returned {len(chunks_out)} chunks for '{tsquery[:60]}'")
    return chunks_out


def fuse_rankings(*rankings: list[dict], k: int = 60) -> list[dict]:
    """
    Merge ranked lists with Reciprocal Rank Fusion (RRF).

    Each chunk scores sum(1 / (k + rank)) over the lists it appears in, so a
    chunk near the top of either list does well and one found by both does
    best. RRF only uses positions, which matters here: cosine distances and
    full-text ranks are on unrelated scales and can't be compared directly.
    k=60 is the value from the original RRF paper (Cormack et al., 2009).
    """
    scores: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], dict] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            key = (chunk["document_id"], chunk["chunk_index"])
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position)
            chunks.setdefault(key, chunk)
    order = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [chunks[key] for key in order]

