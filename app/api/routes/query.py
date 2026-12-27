"""
query.py — POST /query endpoint.

This route receives a natural language question, runs it through
the RAG pipeline, and returns an answer grounded in the ingested documents.

This is the READ side of DataPulse AI — and the most impressive
part to demo. The user asks a question in plain English and gets
a cited, document-grounded answer back in seconds.
"""

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.deps import optional_client_id
from app.core.rag_pipeline import retrieve_context, run_rag_pipeline, stream_rag_pipeline
from app.db.database import get_db
from app.schemas.schemas import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query your documents",
    description=(
        "Ask a natural language question. The RAG pipeline retrieves "
        "relevant chunks from your ingested documents and generates "
        "a grounded answer using an LLM served by Groq."
    ),
)
async def query_documents(
    request: QueryRequest,
    db: Session = Depends(get_db),
    client_id: str | None = Depends(optional_client_id),
) -> QueryResponse:
    """
    Run the RAG pipeline for a user question.

    The heavy lifting is all in rag_pipeline.py — this route just:
      1. Validates the incoming request (Pydantic handles this)
      2. Calls the pipeline
      3. Handles any errors with clear HTTP status codes
      4. Returns the structured response

    Keeping routes thin like this makes them easy to read and test.

    Args:
        request: Validated QueryRequest (question, optional document_ids, top_k).
        db:      PostgreSQL session for logging query history.

    Returns:
        QueryResponse with answer, sources, and performance metadata.

    Raises:
        404: No relevant content found (no documents, or none of the IDs are visible to this client).
        500: LLM call failed or pipeline failure.
    """
    logger.info(
        f"Query received: '{request.question[:60]}' "
        f"| scope={request.scope() or 'all'} | top_k={request.top_k}"
    )

    try:
        response = run_rag_pipeline(
            question=request.question,
            db=db,
            document_ids=request.scope(),
            top_k=request.top_k,
            client_id=client_id,
        )
        # If the pipeline returns a Pydantic model (or a mock with
        # `model_dump()`), convert it to a plain dict so FastAPI's
        # response validation/serialization behaves predictably.
        if hasattr(response, "model_dump"):
            response = response.model_dump()
        return response

    except ValueError as e:
        # ValueError from the pipeline means no chunks found —
        # this is a user error (nothing ingested), not a server error
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )

    except RuntimeError as e:
        # RuntimeError means the LLM call failed —
        # a server-side infrastructure problem
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

    except Exception as e:
        logger.error(f"Unexpected pipeline error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {e}",
        )


@router.post(
    "/query/stream",
    summary="Query your documents (streamed)",
    description=(
        "Same as POST /query, but the answer is streamed token by token as "
        "Server-Sent Events (`text/event-stream`). The first event carries "
        "the sources, then one event per token, then a final event with "
        "`done: true` and the query metadata."
    ),
    responses={200: {"content": {"text/event-stream": {}}}},
)
def query_documents_stream(
    request: QueryRequest,
    db: Session = Depends(get_db),
    client_id: str | None = Depends(optional_client_id),
) -> StreamingResponse:
    """
    Stream a RAG answer as Server-Sent Events.

    Retrieval runs before the stream opens, so "nothing found" is still a
    plain 404 the client can handle like the non-streaming route. Once
    streaming has started the status code is already sent, so a failure
    from the LLM arrives as an `{"error": ..., "done": true}` event.

    This is a sync route on purpose: embedding and the pgvector search are
    blocking calls, and FastAPI runs sync routes (and the sync generator
    behind StreamingResponse) in its threadpool, keeping the event loop free.
    """
    logger.info(
        f"Stream query received: '{request.question[:60]}' "
        f"| scope={request.scope() or 'all'} | top_k={request.top_k}"
    )
    start_time = time.perf_counter()

    try:
        retrieved_chunks, reranked = retrieve_context(
            request.question, db, request.scope(), request.top_k, client_id
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Retrieval failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Retrieval failed unexpectedly. Please try again.",
        )

    return StreamingResponse(
        stream_rag_pipeline(
            request.question, retrieved_chunks, request.scope(), start_time, reranked, client_id
        ),
        media_type="text/event-stream",
        headers={
            # Stop proxies from caching or buffering the stream
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
