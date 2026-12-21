"""
reranker.py — Second-stage ranking with a cross-encoder.

WHY RERANK?
  Vector search embeds the question and each chunk SEPARATELY, then
  compares the two vectors. That is fast enough to scan every chunk, but
  it only measures "directionally similar". A table-of-contents line such
  as "63. Transfer of shares." sits very close to any question about shares,
  even though it answers nothing.

  A cross-encoder reads the question and one chunk TOGETHER, in a single
  pass, and scores how well that chunk answers that question. It is much
  more accurate, but too slow to run over every chunk. So we use both:

    pgvector  → cheap, broad: the 12 nearest chunks   (recall)
    reranker  → careful, narrow: the best 4 of those  (precision)

MODEL:
  Xenova/ms-marco-MiniLM-L-6-v2 via FastEmbed (ONNX, no PyTorch).
  ~80MB, trained on MS MARCO question → passage relevance. On one CPU
  thread it scores a (question, chunk) pair in a few tens of milliseconds.

FAIL-SAFE:
  Reranking is an improvement, never a dependency. If the model cannot
  load or errors, we fall back to the vector order and say so in the
  response (reranking_applied = false).
"""

import logging
from functools import lru_cache

from app.config import get_settings

logger = logging.getLogger(__name__)

# Small batches keep peak memory low on a 500 MiB instance
RERANK_BATCH_SIZE = 4


@lru_cache(maxsize=1)
def get_reranker():
    """Load the cross-encoder once per process (first call downloads ~80MB)."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model_name = get_settings().reranker_model
    logger.info(f"Loading reranker model: {model_name}")
    model = TextCrossEncoder(model_name=model_name, threads=1)
    logger.info("Reranker model loaded successfully")
    return model


def rerank_chunks(question: str, chunks: list[dict], top_k: int) -> tuple[list[dict], bool]:
    """
    Re-order retrieved chunks by cross-encoder relevance and keep the best top_k.

    Args:
        question: The user's question.
        chunks:   Candidates from vector search, nearest first.
        top_k:    How many to keep.

    Returns:
        (chunks, reranked). Each kept chunk gains a "rerank_score" key: the
        cross-encoder's raw logit, higher = more relevant (not a probability).
        If reranking fails, returns the first top_k in vector order and False.
    """
    if len(chunks) <= 1:
        return chunks[:top_k], False

    try:
        scores = list(
            get_reranker().rerank(
                question,
                [c["text"] for c in chunks],
                batch_size=RERANK_BATCH_SIZE,
            )
        )
        if len(scores) != len(chunks):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(chunks)} chunks")
    except Exception as e:
        logger.warning(f"Reranking failed, using vector order instead: {e}", exc_info=True)
        return chunks[:top_k], False

    scored = [{**c, "rerank_score": round(float(s), 4)} for c, s in zip(chunks, scores)]
    # sorted() is stable: equal scores keep their vector order
    ranked = sorted(scored, key=lambda c: c["rerank_score"], reverse=True)[:top_k]

    moved = sum(1 for c in ranked if c not in scored[:top_k])
    logger.info(f"Reranked {len(chunks)} candidates → kept {len(ranked)} ({moved} promoted from below the vector top {top_k})")
    return ranked, True
