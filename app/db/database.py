"""
database.py — SQLAlchemy engine and session factory.

This module is the single source of truth for database connectivity.
Everything that needs a DB session imports get_db() from here.

Key concepts for students:
  - Engine    : the connection pool to PostgreSQL (created once at startup)
  - Session   : a single unit-of-work transaction (created per request)
  - Dependency: FastAPI calls get_db() for every route that needs the DB,
                and guarantees the session is closed when the request ends.
"""

import logging
import time
from typing import Generator

import psycopg2
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Connections ───────────────────────────────────────────────────────────────
# Neon suspends idle databases. The first connection after a suspend is
# sometimes dropped while the compute wakes up ("server closed the connection
# unexpectedly"), so a new connection is only handed to the pool once a test
# query succeeds, retrying a few times first.
CONNECT_ATTEMPTS = 4


def _connect() -> "psycopg2.extensions.connection":
    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        try:
            conn = psycopg2.connect(
                settings.database_url,
                sslmode="require",           # Neon requires SSL
                connect_timeout=10,
                # TCP keepalives stop idle pooled connections dying silently
                keepalives=1,
                keepalives_idle=30,
                keepalives_interval=10,
                keepalives_count=3,
            )
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            conn.rollback()
            return conn
        except psycopg2.OperationalError as e:
            if attempt == CONNECT_ATTEMPTS:
                raise
            logger.warning(f"DB connect attempt {attempt} failed ({str(e).strip()[:80]}); retrying")
            time.sleep(attempt)


# ── Engine ────────────────────────────────────────────────────────────────────
# The engine manages a connection pool to PostgreSQL.
engine = create_engine(
    "postgresql+psycopg2://",
    creator=_connect,
    pool_pre_ping=True,          # Detects stale connections before each checkout
    pool_recycle=300,            # Recycle connections every 5 min — Neon times out idle connections
    use_native_hstore=False,     # Skip the hstore lookup on connect; we don't use hstore
    echo=settings.debug,
)

# ── Session Factory ───────────────────────────────────────────────────────────
# SessionLocal is a factory — calling SessionLocal() gives us a new session.
# autocommit=False means we control when transactions are committed.
# autoflush=False means SQLAlchemy won't write to the DB until we say so.
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that provides a database session per request.

    Usage in a route:
        @router.get("/example")
        def example(db: Session = Depends(get_db)):
            ...

    The try/finally pattern guarantees the session is always closed,
    even if an exception is raised inside the route handler.
    This prevents connection leaks that would eventually exhaust the pool.
    """
    db = SessionLocal()
    try:
        yield db          # FastAPI injects this session into the route
    finally:
        db.close()        # Always runs — even if the route raised an exception