"""documents: owner and sample flag, so each visitor has their own library

Existing documents were public, so they become shared read-only samples.
Any later row without an owner or the flag is visible to nobody.

Revision ID: f7a4c2d9e1b6
Revises: e5b1c9d3f7a4
Create Date: 2026-12-27
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "f7a4c2d9e1b6"
down_revision: Union[str, None] = "e5b1c9d3f7a4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("client_id", sa.String(length=64), nullable=True))
    op.add_column(
        "documents", sa.Column("is_sample", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    op.create_index("ix_documents_client_id", "documents", ["client_id"])
    op.add_column("ingest_jobs", sa.Column("client_id", sa.String(length=64), nullable=True))
    op.execute("UPDATE documents SET is_sample = true")


def downgrade() -> None:
    # Code from before this migration shows every document to everyone
    private = op.get_bind().scalar(sa.text("SELECT count(*) FROM documents WHERE NOT is_sample"))
    if private:
        raise RuntimeError(
            f"{private} private document(s) would become public. Delete them before downgrading."
        )
    op.drop_column("ingest_jobs", "client_id")
    op.drop_index("ix_documents_client_id", table_name="documents")
    op.drop_column("documents", "is_sample")
    op.drop_column("documents", "client_id")
