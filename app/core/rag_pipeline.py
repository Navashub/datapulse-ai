"""
rag_pipeline.py — The centrepiece of DataPulse AI.

WHAT IS RAG? (Retrieval Augmented Generation)
  RAG solves a fundamental problem with LLMs: they only know what
  they were trained on. They cannot answer questions about YOUR documents.

  RAG fixes this in three steps:

  1. RETRIEVE  — embed the question, find the most relevant chunks
                 from pgvector (your documents, not the internet)

  2. AUGMENT   — build a prompt that includes those chunks as context,
                 so the LLM has the information it needs to answer

  3. GENERATE  — send the augmented prompt to the LLM and return
                 its answer to the user

  The LLM is not searching — it's READING. We do the searching.
  The LLM just reads what we give it and summarises an answer.

ANALOGY:
  Imagine an open-book exam. The student (LLM) can't remember everything,
  but we find the right pages of the textbook (retrieval) and put them
  in front of the student. They read those pages and write the answer.
  RAG is the person finding the right pages.
"""

import json
import logging
import time
import uuid
from collections.abc import Iterator
from typing import NamedTuple

from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.embeddings import embed_query
from app.core.reranker import rerank_chunks
from app.core.vector_store import fuse_rankings, search_keyword_chunks, search_similar_chunks
from app.db import crud
from app.db.database import SessionLocal
from app.schemas.schemas import QueryResponse, SourceChunk

logger = logging.getLogger(__name__)


def build_rag_prompt(question: str, context_chunks: list[dict]) -> str:
    """
    Build the prompt we send to the LLM.

    This is where RAG happens — we inject the retrieved chunks into
    the prompt as context, so the LLM answers from OUR documents,
    not from its training data.

    The prompt engineering here follows three principles:
      1. Tell the LLM exactly what role it plays
      2. Give it the context clearly labelled
      3. Tell it what to do if the context doesn't contain the answer
         (this prevents hallucination)

    Args:
        question:       The user's original question.
        context_chunks: Retrieved chunks from the vector store.

    Returns:
        A formatted prompt string ready to send to the LLM.
    """
    # Format each chunk with its source filename so the LLM can
    # reference where information came from
    context_parts = []
    for i, chunk in enumerate(context_chunks, start=1):
        context_parts.append(
            f"[{i}] {chunk['filename']}\n{chunk['text']}"
        )

    context_text = "\n\n".join(context_parts)

    # The system-style instruction is baked into the user prompt here
    # to keep the request a simple single-turn prompt
    prompt = f"""You are a helpful document assistant. Answer the user's question using ONLY the
numbered sources below. Do not use outside knowledge.

Rules:
- Cite the sources you use inline with their number in square brackets, like [1] or [2][3].
- If the sources answer only part of the question, answer that part and say plainly
  which part the documents do not cover.
- If none of the sources are relevant, reply exactly:
  "I could not find a clear answer in the provided documents."
- Be concise. Use short paragraphs or bullet points where they help.

SOURCES:
{context_text}

QUESTION:
{question}

ANSWER:"""

    return prompt


GROQ_TEMPERATURE = 0.3   # Lower temperature = more factual, less creative
GROQ_MAX_TOKENS = 1024


class Retrieved(NamedTuple):
    chunks: list[dict]
    reranked: bool


def retrieve_context(
    question: str,
    db: Session,
    document_ids: list[str] | None = None,
    top_k: int | None = None,
    client_id: str | None = None,
) -> Retrieved:
    """
    Steps 1-2 of RAG: embed the question, fetch candidates, rerank them.

    Shared by the blocking and the streaming pipelines, so both answer
    from exactly the same context, and this is the one place that decides
    which documents a question may search: the client's own and the samples.

    Candidates come from two searches, fused by rank (hybrid search):
      - pgvector: the rerank_top_n nearest chunks by meaning
      - Postgres full-text: the keyword_top_n best matches on the words
    The cross-encoder then keeps the best top_k of the combined set.

    Raises:
        ValueError: If no chunks are found (empty store, or no document IDs this client can see).
    """
    settings = get_settings()
    top_k = top_k or settings.rag_top_k
    n_candidates = max(top_k, settings.rerank_top_n) if settings.enable_reranking else top_k

    allowed_ids = crud.visible_document_ids(db, client_id, document_ids)
    if not allowed_ids:
        raise ValueError("No relevant content found. Make sure documents have been ingested before querying.")

    # Turn the question into a vector so we can compare it to stored chunk vectors
    logger.info(f"RAG pipeline started | question='{question[:60]}...'")
    query_vector = embed_query(question)

    # Ask pgvector: "which stored chunks are most similar to this question?"
    retrieved_chunks = search_similar_chunks(
        db,
        query_embedding=query_vector,
        top_k=n_candidates,
        document_ids=allowed_ids,
    )

    if settings.enable_hybrid_search:
        try:
            keyword_chunks = search_keyword_chunks(
                db,
                question=question,
                query_embedding=query_vector,
                top_k=settings.keyword_top_n,
                document_ids=allowed_ids,
            )
        except Exception as e:
            # Keyword search is an addition: never fail a question because of it
            logger.warning(f"Keyword search failed, using vector results only: {e}", exc_info=True)
            db.rollback()
            keyword_chunks = []
        retrieved_chunks = fuse_rankings(retrieved_chunks, keyword_chunks)

    if not retrieved_chunks:
        # No chunks means either the vector store is empty or the
        # document_id filter returned nothing — tell the user clearly
        raise ValueError(
            "No relevant content found. "
            "Make sure documents have been ingested before querying."
        )

    logger.info(f"Retrieved {len(retrieved_chunks)} candidate chunks")

    if settings.enable_reranking:
        chunks, reranked = rerank_chunks(question, retrieved_chunks, top_k)
        return Retrieved(chunks, reranked)
    return Retrieved(retrieved_chunks[:top_k], False)


def to_sources(retrieved_chunks: list[dict]) -> list[SourceChunk]:
    """Map retrieved chunks to the public SourceChunk schema."""
    return [
        SourceChunk(
            chunk_index=chunk["chunk_index"],
            text=chunk["text"],
            document_id=chunk["document_id"],
            filename=chunk["filename"],
            score=round(1 - chunk["distance"], 4),
            rerank_score=chunk.get("rerank_score"),
        )
        for chunk in retrieved_chunks
    ]


def _groq_client():
    from groq import Groq
    return Groq(api_key=get_settings().groq_api_key)


def _log_query(
    db: Session,
    *,
    query_id: str,
    question: str,
    answer: str,
    document_ids: list[str] | None,
    sources: list[SourceChunk],
    reranked: bool,
    elapsed: float,
    client_id: str | None,
) -> None:
    """Store every query for history and analytics."""
    crud.create_query_history(
        db,
        query_id=query_id,
        question=question,
        answer=answer,
        # query_history links to one document; multi-document scopes log NULL
        document_id=document_ids[0] if document_ids and len(document_ids) == 1 else None,
        chunks_retrieved=len(sources),
        response_time_seconds=elapsed,
        document_ids=document_ids,
        sources=[s.model_dump() for s in sources],
        model_used=get_settings().groq_model,
        reranking_applied=reranked,
        client_id=client_id,
    )


def run_rag_pipeline(
    question: str,
    db: Session,
    document_ids: list[str] | None = None,
    top_k: int | None = None,
    client_id: str | None = None,
) -> QueryResponse:
    """
    Execute the full RAG pipeline: retrieve → augment → generate → log.

    Pipeline steps:
      1. Embed the question
      2. Search pgvector for similar chunks
      3. Build a prompt with the retrieved context
      4. Send to the Groq-hosted LLM and get an answer
      5. Log the query to PostgreSQL
      6. Return a structured response with sources

    Raises:
        RuntimeError: If the Groq API call fails.
        ValueError:   If no chunks are found (empty vector store).
    """
    settings = get_settings()
    start_time = time.perf_counter()  # High-precision timer for latency tracking

    # ── STEPS 1-2: EMBED + RETRIEVE ──────────────────────────────────────────
    retrieved_chunks, reranked = retrieve_context(question, db, document_ids, top_k, client_id)

    # ── STEP 3: BUILD THE AUGMENTED PROMPT ───────────────────────────────────
    prompt = build_rag_prompt(question, retrieved_chunks)

    # ── STEP 4: GENERATE AN ANSWER VIA GROQ ──────────────────────────────────
    # Groq serves open-weight models on custom LPU hardware, so answers
    # typically arrive in 1-2 seconds.
    try:
        logger.info(f"Sending prompt to Groq model: {settings.groq_model}")
        completion = _groq_client().chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
        )
        answer = completion.choices[0].message.content.strip()

    except Exception as e:
        raise RuntimeError(
            f"Groq API call failed. Check your GROQ_API_KEY in .env\n"
            f"Error: {e}"
        ) from e

    # ── STEP 5: LOG TO POSTGRESQL ─────────────────────────────────────────────
    elapsed = time.perf_counter() - start_time
    query_id = str(uuid.uuid4())
    logger.info(f"RAG pipeline complete | time={elapsed:.2f}s | query_id={query_id}")

    sources = to_sources(retrieved_chunks)
    _log_query(
        db,
        query_id=query_id,
        question=question,
        answer=answer,
        document_ids=document_ids,
        sources=sources,
        reranked=reranked,
        elapsed=elapsed,
        client_id=client_id,
    )

    # ── STEP 6: BUILD AND RETURN STRUCTURED RESPONSE ──────────────────────────
    return QueryResponse(
        query_id=query_id,
        question=question,
        answer=answer,
        sources=sources,
        chunks_retrieved=len(retrieved_chunks),
        response_time_seconds=round(elapsed, 3),
        model_used=settings.groq_model,
        reranking_applied=reranked,
    )


# ── Streaming (Server-Sent Events) ────────────────────────────────────────────

def sse(payload: dict) -> str:
    """Format one Server-Sent Event: a `data:` line followed by a blank line."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def stream_rag_pipeline(
    question: str,
    retrieved_chunks: list[dict],
    document_ids: list[str] | None,
    start_time: float,
    reranked: bool = False,
    client_id: str | None = None,
) -> Iterator[str]:
    """
    Steps 3-6 of RAG, streamed: yields SSE events as Groq generates tokens.

    Retrieval happens before this generator starts (see the route), so an
    empty result can still be returned as a normal 404 instead of a stream.

    Event order:
      data: {"sources": [...], "done": false}        sources first, so the
                                                      UI can link citations
      data: {"token": "The", "done": false}          one per streamed delta
      data: {"done": true, "query_id": ..., ...}     final metadata
    or, if generation fails part-way:
      data: {"error": "...", "done": true}

    WHY SSE AND NOT WEBSOCKETS:
      The answer only flows one way (server → browser), over a plain HTTP
      response that proxies, CDNs and the browser already understand.
      WebSockets add a two-way protocol we don't need here.
    """
    settings = get_settings()
    sources = to_sources(retrieved_chunks)
    yield sse({"sources": [s.model_dump() for s in sources], "reranking_applied": reranked, "done": False})

    prompt = build_rag_prompt(question, retrieved_chunks)
    parts: list[str] = []
    stream = None
    try:
        logger.info(f"Streaming from Groq model: {settings.groq_model}")
        stream = _groq_client().chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            token = chunk.choices[0].delta.content
            if token:
                parts.append(token)
                yield sse({"token": token, "done": False})
    except Exception as e:
        logger.error(f"Groq streaming failed: {e}", exc_info=True)
        yield sse({"error": "The language model failed to respond. Please try again.", "done": True})
        return
    finally:
        if stream is not None and hasattr(stream, "close"):
            stream.close()

    answer = "".join(parts).strip()
    elapsed = time.perf_counter() - start_time
    query_id = str(uuid.uuid4())
    logger.info(f"RAG stream complete | time={elapsed:.2f}s | query_id={query_id}")

    # The request's session may already be closed once the response has
    # started, so the history row is written with a session of its own.
    # Logging must never break an answer that was already delivered.
    try:
        with SessionLocal() as log_db:
            _log_query(
                log_db,
                query_id=query_id,
                question=question,
                answer=answer,
                document_ids=document_ids,
                sources=sources,
                reranked=reranked,
                elapsed=elapsed,
                client_id=client_id,
            )
    except Exception as e:
        logger.error(f"Could not log streamed query: {e}", exc_info=True)

    yield sse({
        "done": True,
        "query_id": query_id,
        "answer": answer,
        "chunks_retrieved": len(retrieved_chunks),
        "response_time_seconds": round(elapsed, 3),
        "model_used": settings.groq_model,
        "reranking_applied": reranked,
    })
