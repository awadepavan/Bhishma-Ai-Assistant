"""Semantic memory: embeddings, archived status, confirmation timestamp

Revision ID: a3c91b7d2e40
Revises: 7f444e8c08c0
Create Date: Phase 8

Three changes, all additive:

* `memory_embeddings` holds one vector per memory, tagged with the space it
  belongs to.
* `memories.last_confirmed_at` records when the *user* last reaffirmed a fact,
  which is not the same as when Bhishma last read it.
* `memories.consolidated_into_memory_id` records a memory folded into another
  as a restatement — a different relationship from supersession, and kept in
  its own column so the two stay distinguishable.
* The status CHECK constraint gains `archived`.

The constraint change is the only one that rewrites a table. SQLite cannot
alter a CHECK in place, so batch mode recreates `memories` and copies the rows.
Existing data is preserved: nothing is dropped, and the new column is nullable
so every existing row remains valid.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

import app.database.base

revision = "a3c91b7d2e40"
down_revision = "7f444e8c08c0"
branch_labels = None
depends_on = None


# Kept as literals rather than imported from the application enum: a migration
# describes the schema at a point in history, and must not change meaning
# later because someone added an enum member.
_OLD_STATUSES = ("active", "inactive", "superseded")
_NEW_STATUSES = ("active", "inactive", "superseded", "archived")


def upgrade() -> None:
    op.create_table(
        "memory_embeddings",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("memory_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        # Packed little-endian float32; BLOB on SQLite, BYTEA on PostgreSQL.
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", app.database.base.UtcDateTime(), nullable=False),
        sa.Column("updated_at", app.database.base.UtcDateTime(), nullable=False),
        sa.CheckConstraint("dimensions > 0", name="positive_dimensions"),
        # CASCADE: a forgotten memory must not leave its vector behind.
        sa.ForeignKeyConstraint(
            ["memory_id"],
            ["memories.id"],
            name=op.f("fk_memory_embeddings_memory_id_memories"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memory_embeddings")),
        sa.UniqueConstraint("memory_id", name="uq_memory_embeddings_memory"),
    )
    op.create_index(
        "ix_memory_embeddings_model",
        "memory_embeddings",
        ["provider", "model", "dimensions"],
        unique=False,
    )

    with op.batch_alter_table("memories", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("last_confirmed_at", app.database.base.UtcDateTime(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("consolidated_into_memory_id", sa.Uuid(as_uuid=True), nullable=True)
        )
        batch_op.create_foreign_key(
            op.f("fk_memories_consolidated_into_memory_id_memories"),
            "memories",
            ["consolidated_into_memory_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.drop_constraint("valid_status", type_="check")
        batch_op.create_check_constraint("valid_status", f"status IN {_NEW_STATUSES}")


def downgrade() -> None:
    # Archived memories would violate the restored constraint, so they are
    # moved back to inactive first. That loses the distinction between "aged
    # out" and "forgotten", which is unavoidable when the schema can no longer
    # express it — but it is better than a migration that refuses to run.
    op.execute("UPDATE memories SET status = 'inactive' WHERE status = 'archived'")

    with op.batch_alter_table("memories", schema=None) as batch_op:
        batch_op.drop_constraint("valid_status", type_="check")
        batch_op.create_check_constraint("valid_status", f"status IN {_OLD_STATUSES}")
        batch_op.drop_column("consolidated_into_memory_id")
        batch_op.drop_column("last_confirmed_at")

    op.drop_index("ix_memory_embeddings_model", table_name="memory_embeddings")
    op.drop_table("memory_embeddings")
