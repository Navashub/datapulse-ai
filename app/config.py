"""
config.py — Centralised application configuration.

All settings are read from environment variables (or a .env file).
Using pydantic-settings means:
  1. Every setting is type-checked at startup — the app refuses to start
     with bad config rather than failing mysteriously at runtime.
  2. There is ONE place to look for every configurable value.
  3. Secrets never appear in source code.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    pydantic-settings automatically reads from a .env file in the
    working directory, then from actual environment variables
    (environment variables take priority — important for production).
    """

    # ── Application ───────────────────────────────────────────────────────────
    app_name: str = "DataPulse AI"
    app_version: str = "1.0.0"
    debug: bool = False

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    # Full connection URL format:
    # postgresql://username:password@host:port/database_name
    database_url: str

    # ── RAG Pipeline Tuning ───────────────────────────────────────────────────
    # How many text chunks to retrieve from pgvector before sending to the LLM.
    # Higher = more context, but also more tokens for the LLM to process.
    rag_top_k: int = 4

    # Reranking: fetch rerank_top_n candidates from pgvector, re-score each
    # (question, chunk) pair with a cross-encoder, keep the best rag_top_k.
    enable_reranking: bool = True
    rerank_top_n: int = 12
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Hybrid search: also run Postgres full-text search and fuse its
    # keyword_top_n best matches with the vector candidates.
    enable_hybrid_search: bool = True
    keyword_top_n: int = 6

    # Maximum number of characters per text chunk when splitting documents.
    # Smaller chunks = more precise retrieval. Larger chunks = more context per result.
    chunk_size: int = 500

    # How many characters consecutive chunks share.
    # Overlap prevents answers being cut off at chunk boundaries.
    chunk_overlap: int = 50
    chunking_strategy: str = "auto"

    # ── Groq API (LLM generation) ─────────────────────────────────────────────
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # Tell pydantic-settings to load from a .env file automatically.
    # extra="ignore" means unknown variables in .env don't cause errors —
    # useful when students add their own variables for experimentation.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the application settings singleton.

    @lru_cache ensures Settings() is only instantiated ONCE, no matter
    how many times get_settings() is called across the app. This is
    important because each instantiation reads and validates the .env file.

    FastAPI's dependency injection system calls this function, so every
    route that needs config just declares: settings = Depends(get_settings)
    """
    return Settings()