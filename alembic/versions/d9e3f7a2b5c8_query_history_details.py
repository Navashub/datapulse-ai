"""query_history: client scope, sources and metadata for history + analytics

Revision ID: d9e3f7a2b5c8
Revises: c4d8a2e6f1b3
Create Date: 2026-12-21
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d9e3f7a2b5c8"
down_revision: Union[str, None] = "c4d8a2e6f1b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # All nullable: rows logged before this migration simply lack the details
    op.add_column("query_history", sa.Column("client_id", sa.String(length=64), nullable=True))
    op.add_column("query_history", sa.Column("document_ids", postgresql.JSONB(), nullable=True))
    op.add_column("query_history", sa.Column("sources", postgresql.JSONB(), nullable=True))
    op.add_column("query_history", sa.Column("model_used", sa.String(length=100), nullable=True))
    op.add_column("query_history", sa.Column("reranking_applied", sa.Boolean(), nullable=True))
    op.create_index("ix_query_history_client_id", "query_history", ["client_id"])
    op.create_index("ix_query_history_created_at", "query_history", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_query_history_created_at", table_name="query_history")
    op.drop_index("ix_query_history_client_id", table_name="query_history")
    op.drop_column("query_history", "reranking_applied")
    op.drop_column("query_history", "model_used")
    op.drop_column("query_history", "sources")
    op.drop_column("query_history", "document_ids")
    op.drop_column("query_history", "client_id")
