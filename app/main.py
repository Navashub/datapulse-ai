"""
main.py — FastAPI application factory.

This is the entry point of DataPulse AI. It:
  1. Creates the FastAPI app instance
  2. Registers all routers (routes)
  3. Sets up logging
  4. Adds startup/shutdown lifecycle hooks
  5. Provides the ASGI app object that uvicorn serves

PATTERN — Application Factory:
  We define the app here but never import it in other modules.
  Other modules import from config, db, core — never from main.
  This keeps the dependency graph clean and makes testing easy.
"""

import logging
import sys
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.api.routes import analytics, documents, health, ingest, queries, query

# ── Logging Setup ─────────────────────────────────────────────────────────────
# Configure logging once at startup — all modules use logging.getLogger(__name__)
# which flows up to this root configuration.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),  # Print to console
    ],
)

logger = logging.getLogger(__name__)
settings = get_settings()


def _warm_models() -> None:
    """Download and load the embedding and reranking models ahead of the first query."""
    try:
        from app.core.embeddings import get_embedding_model
        get_embedding_model()
        if settings.enable_reranking:
            from app.core.reranker import get_reranker
            get_reranker()
    except Exception as e:  # warming is best effort; first use will retry
        logger.warning(f"Model warm-up failed: {e}")


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (before yield) and once at shutdown (after)."""
    logger.info("=" * 60)
    logger.info(f"  {settings.app_name} v{settings.app_version}")
    logger.info(f"  LLM (Groq)    : {settings.groq_model}")
    logger.info(f"  Vector store  : PostgreSQL + pgvector")
    logger.info(f"  Chunking      : {settings.chunking_strategy}")
    logger.info(f"  Debug mode    : {settings.debug}")
    logger.info("=" * 60)
    logger.info(f"  Reranking     : {settings.reranker_model if settings.enable_reranking else 'off'}")
    logger.info("DataPulse AI is ready. API docs at /docs")
    # Load the models in the background so the first question doesn't pay for
    # the download, while the app still starts serving immediately.
    threading.Thread(target=_warm_models, name="warm-models", daemon=True).start()
    yield
    logger.info("DataPulse AI shutting down. Goodbye.")


# ── App Instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered document intelligence API. "
        "Ingest documents, then ask questions about them in plain English. "
        "Powered by FastEmbed embeddings, pgvector search and Groq-hosted LLMs."
    ),
    docs_url="/docs",       # Swagger UI at /docs
    redoc_url="/redoc",     # ReDoc UI at /redoc
    lifespan=lifespan,
)


# ── CORS Middleware ───────────────────────────────────────────────────────────
# CORS allows browser-based frontends to call this API.
# allow_origins=["*"] is fine for local development — restrict
# this to specific domains in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Router Registration ───────────────────────────────────────────────────────
# All routes are prefixed with /api/v1 — versioning from day one
# means we can ship /api/v2 later without breaking existing clients.
API_PREFIX = "/api/v1"

app.include_router(health.router, prefix=API_PREFIX, tags=["Health"])
app.include_router(ingest.router, prefix=API_PREFIX, tags=["Ingest"])
app.include_router(query.router,  prefix=API_PREFIX, tags=["Query"])
app.include_router(documents.router, prefix=API_PREFIX, tags=["Documents"])
app.include_router(queries.router, prefix=API_PREFIX, tags=["History"])
app.include_router(analytics.router, prefix=API_PREFIX, tags=["Analytics"])


# ── Root Redirect ─────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to the API docs — friendlier than a 404."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")