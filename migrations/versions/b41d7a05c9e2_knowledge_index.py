"""Knowledge index: documents, chunks and their embeddings

Revision ID: b41d7a05c9e2
Revises: 7cfde90ef448
Create Date: Knowledge Base Step 4

Purely additive. Three new tables and nothing else — no column is altered, no
constraint is rebuilt, and no existing table is touched, so conversations,
messages, memories, memory embeddings, the profile, conversation summaries and
conversation facts are all carried through untouched.

That matters more than usual here. Phase 8's migration had to rebuild
`memories` in batch mode to widen a CHECK constraint; this one deliberately
has no such step, which is why `downgrade()` can simply drop what `upgrade()`
created and leave the database exactly as it found it.

The cascade runs `knowledge_documents → knowledge_chunks →
knowledge_embeddings`. Deleting a document removes its chunks and their
vectors, which is the behaviour sync depends on when a Markdown file is
deleted from `data/`. On SQLite that requires `PRAGMA foreign_keys=ON`, set
per connection in `app/database/database.py`.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

import app.database.base

revision = "b41d7a05c9e2"
down_revision = "7cfde90ef448"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "knowledge_documents",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        # POSIX and relative to the knowledge root; never an absolute path, so
        # the index survives the project folder moving.
        sa.Column("relative_path", sa.String(length=500), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("stem", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=120), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("last_indexed_at", app.database.base.UtcDateTime(), nullable=True),
        sa.Column("created_at", app.database.base.UtcDateTime(), nullable=False),
        sa.Column("updated_at", app.database.base.UtcDateTime(), nullable=False),
        sa.CheckConstraint("size_bytes >= 0", name="valid_size"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_knowledge_documents")),
        sa.UniqueConstraint("relative_path", name="uq_knowledge_documents_path"),
    )
    op.create_index(
        "ix_knowledge_documents_category",
        "knowledge_documents",
        ["category"],
        unique=False,
    )

    op.create_table(
        "knowledge_chunks",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        # The Step 3 identifier: deterministic, scoped to the heading path, and
        # stable when unrelated sections are edited around it.
        sa.Column("chunk_id", sa.String(length=64), nullable=False),
        sa.Column("document_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        # JSON, so the structure stays queryable and a breadcrumb can be
        # rebuilt from it. The reverse is not possible.
        sa.Column("heading_path", sa.JSON(), nullable=False),
        sa.Column("heading_trail", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        # The exact text handed to the embedding provider.
        sa.Column("contextual_content", sa.Text(), nullable=False),
        sa.Column("chunk_hash", sa.String(length=64), nullable=False),
        sa.Column("document_hash", sa.String(length=64), nullable=False),
        sa.Column("start_line", sa.Integer(), nullable=True),
        sa.Column("end_line", sa.Integer(), nullable=True),
        sa.Column("token_estimate", sa.Integer(), nullable=False),
        sa.Column("is_split", sa.Boolean(), nullable=False),
        sa.Column("is_oversized", sa.Boolean(), nullable=False),
        sa.Column("created_at", app.database.base.UtcDateTime(), nullable=False),
        sa.Column("updated_at", app.database.base.UtcDateTime(), nullable=False),
        sa.CheckConstraint("chunk_index >= 0", name="valid_chunk_index"),
        sa.CheckConstraint("token_estimate >= 0", name="valid_token_estimate"),
        sa.CheckConstraint(
            "(start_line IS NULL AND end_line IS NULL) "
            "OR (start_line >= 1 AND end_line >= start_line)",
            name="valid_line_range",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["knowledge_documents.id"],
            name=op.f("fk_knowledge_chunks_document_id_knowledge_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_knowledge_chunks")),
        sa.UniqueConstraint("chunk_id", name="uq_knowledge_chunks_chunk_id"),
    )
    op.create_index(
        "ix_knowledge_chunks_document", "knowledge_chunks", ["document_id"], unique=False
    )
    op.create_index(
        "ix_knowledge_chunks_hash", "knowledge_chunks", ["chunk_hash"], unique=False
    )

    op.create_table(
        "knowledge_embeddings",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("knowledge_chunk_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        # Packed little-endian float32; BLOB on SQLite, BYTEA on PostgreSQL.
        # The same encoding as memory_embeddings, in a separate table because
        # the two have different lifecycles.
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("embedded_at", app.database.base.UtcDateTime(), nullable=False),
        sa.Column("created_at", app.database.base.UtcDateTime(), nullable=False),
        sa.Column("updated_at", app.database.base.UtcDateTime(), nullable=False),
        sa.CheckConstraint("dimensions > 0", name="positive_dimensions"),
        sa.ForeignKeyConstraint(
            ["knowledge_chunk_id"],
            ["knowledge_chunks.id"],
            name=op.f("fk_knowledge_embeddings_knowledge_chunk_id_knowledge_chunks"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_knowledge_embeddings")),
        sa.UniqueConstraint("knowledge_chunk_id", name="uq_knowledge_embeddings_chunk"),
    )
    op.create_index(
        "ix_knowledge_embeddings_model",
        "knowledge_embeddings",
        ["provider", "model", "dimensions"],
        unique=False,
    )


def downgrade() -> None:
    """Drop the index. No user data is lost — every row is derived from `data/`.

    This is the one downgrade in the project that is genuinely free: running
    `sync` again reproduces the whole index from the Markdown files, at the
    cost of re-embedding.
    """
    op.drop_index("ix_knowledge_embeddings_model", table_name="knowledge_embeddings")
    op.drop_table("knowledge_embeddings")
    op.drop_index("ix_knowledge_chunks_hash", table_name="knowledge_chunks")
    op.drop_index("ix_knowledge_chunks_document", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
    op.drop_index("ix_knowledge_documents_category", table_name="knowledge_documents")
    op.drop_table("knowledge_documents")
