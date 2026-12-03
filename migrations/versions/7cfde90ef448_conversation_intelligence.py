"""Conversation intelligence: summaries and conversation-local facts

Revision ID: 7cfde90ef448
Revises: a3c91b7d2e40
Create Date: Phase 9

Purely additive: two new tables and nothing else. No existing table is
altered, no column is dropped and no row is rewritten, so every conversation,
message, memory, profile, embedding and lifecycle record from Phases 1-8
survives untouched — including on SQLite, where an ALTER would have meant
rebuilding a table.

Both tables cascade from `conversations`, unlike `memories`, which uses
SET NULL. That difference is the schema stating the distinction this phase is
built on: a summary or a conversation fact has no meaning outside the
conversation it belongs to and should not outlive it, whereas a memory is
about the *user* and must survive the conversation that produced it.

Existing conversations get no summary here. They acquire one the first time
they grow past the checkpoint threshold, so nothing needs backfilling and
nothing about the upgrade depends on a provider being reachable.

Before running this against real data, take a backup with
`python scripts/backup_db.py` — never a plain file copy. See
app/database/backup.py.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

import app.database.base  # custom column types (UtcDateTime) render with this prefix

revision = "7cfde90ef448"
down_revision = "a3c91b7d2e40"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('conversation_facts',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('conversation_id', sa.Uuid(), nullable=False),
    sa.Column('content', sa.Text(), nullable=False),
    sa.Column('normalized_content', sa.Text(), nullable=False),
    sa.Column('kind', sa.String(length=24), nullable=False),
    sa.Column('importance', sa.Float(), nullable=False),
    sa.Column('pinned', sa.Boolean(), nullable=False),
    sa.Column('first_seen_sequence', sa.Integer(), nullable=False),
    sa.Column('last_seen_sequence', sa.Integer(), nullable=False),
    sa.Column('created_at', app.database.base.UtcDateTime(timezone=True), nullable=False),
    sa.Column('updated_at', app.database.base.UtcDateTime(timezone=True), nullable=False),
    sa.CheckConstraint("kind IN ('identifier', 'technical', 'constraint', 'state', 'other')", name=op.f('ck_conversation_facts_valid_fact_kind')),
    sa.CheckConstraint('importance >= 0.0 AND importance <= 1.0', name=op.f('ck_conversation_facts_fact_importance_range')),
    sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], name=op.f('fk_conversation_facts_conversation_id_conversations'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_conversation_facts')),
    sa.UniqueConstraint('conversation_id', 'normalized_content', name='uq_conversation_fact')
    )
    with op.batch_alter_table('conversation_facts', schema=None) as batch_op:
        batch_op.create_index('ix_conversation_facts_conversation', ['conversation_id'], unique=False)

    op.create_table('conversation_summaries',
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('conversation_id', sa.Uuid(), nullable=False),
    sa.Column('data', sa.JSON(), nullable=False),
    sa.Column('overview', sa.Text(), nullable=False),
    sa.Column('current_goal', sa.Text(), nullable=True),
    sa.Column('covered_through_sequence', sa.Integer(), nullable=False),
    sa.Column('source_message_count', sa.Integer(), nullable=False),
    sa.Column('schema_version', sa.Integer(), nullable=False),
    sa.Column('revision', sa.Integer(), nullable=False),
    sa.Column('created_at', app.database.base.UtcDateTime(timezone=True), nullable=False),
    sa.Column('updated_at', app.database.base.UtcDateTime(timezone=True), nullable=False),
    sa.CheckConstraint('covered_through_sequence >= 0', name=op.f('ck_conversation_summaries_valid_coverage')),
    sa.CheckConstraint('source_message_count >= 0', name=op.f('ck_conversation_summaries_valid_source_count')),
    sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], name=op.f('fk_conversation_summaries_conversation_id_conversations'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_conversation_summaries')),
    sa.UniqueConstraint('conversation_id', name='uq_conversation_summary')
    )


def downgrade() -> None:
    # Dropping these loses derived state only. Every message the summaries
    # described is still in `messages`, so a later re-upgrade rebuilds them
    # from the raw conversation rather than recovering them.
    op.drop_table('conversation_summaries')
    with op.batch_alter_table('conversation_facts', schema=None) as batch_op:
        batch_op.drop_index('ix_conversation_facts_conversation')

    op.drop_table('conversation_facts')
