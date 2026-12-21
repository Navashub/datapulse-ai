"""document_chunks: GIN full-text index for hybrid (keyword + vector) search

Revision ID: e5b1c9d3f7a4
Revises: d9e3f7a2b5c8
Create Date: 2026-12-21
"""
from typing import Sequence, Union

from alembic import op

revision: str = "e5b1c9d3f7a4"
down_revision: Union[str, None] = "d9e3f7a2b5c8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Expression index: the query must use exactly to_tsvector('english'::regconfig, text)
    # (see app/core/vector_store.py) for Postgres to pick it.
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_fts "
        "ON document_chunks USING gin (to_tsvector('english'::regconfig, text))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_fts")
