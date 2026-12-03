"""ORM models.

Four storage concepts, deliberately kept in separate tables:

* `conversations` / `messages` — raw history. "What did we talk about?"
* `memories`                   — distilled facts. "What does Bhishma know?"
* `user_profiles`              — structured stable identity. "Who am I?"
* `knowledge_*`                — indexed documents. "What did I write down?"

Merging any two of these is the mistake this project is designed to avoid.
The last is the newest and the most tempting to fold into `memories`: both
are "things Bhishma knows". They are not the same. A memory is Bhishma's, is
inferred, and can be wrong; a knowledge document is the user's, is authored,
and is only ever as stale as the file on disk.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, TimestampMixin, UtcDateTime, new_uuid, utcnow
from app.memory.schemas import MemoryCategory, MemorySource, MemoryStatus

# Single-user for now, but every owned row carries user_id so multi-user is a
# query change rather than a migration.
DEFAULT_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")

# Roles that can appear on a stored item. `None` is legitimate: SDK items such
# as function_call / function_call_output carry no role at all.
MESSAGE_ROLES = ("user", "assistant", "system", "tool", "developer")

# Coarse classification of the SDK item, used for filtering without having to
# parse `raw_item` JSON in SQL.
ITEM_TYPES = (
    "message",
    "function_call",
    "function_call_output",
    "reasoning",
    "other",
)


class Conversation(Base, TimestampMixin):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True), default=DEFAULT_USER_ID, nullable=False, index=True
    )
    # Untitled until the first user message arrives; derived locally, never by an LLM call.
    title: Mapped[str | None] = mapped_column(sa.String(200), nullable=True)
    archived: Mapped[bool] = mapped_column(sa.Boolean, default=False, nullable=False, index=True)

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.sequence_number",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Conversation {self.id} title={self.title!r}>"


class Message(Base):
    """One item of conversation history.

    `raw_item` is canonical: it is exactly the `TResponseInputItem` dict the
    Agents SDK handed us, round-tripped without loss. `role`, `content` and
    `item_type` are *derived projections* of it, stored so the UI and future
    history search can read history without re-parsing JSON in SQL.
    """

    __tablename__ = "messages"
    __table_args__ = (
        # Deterministic ordering, and the guard that makes sequence allocation safe.
        sa.UniqueConstraint("conversation_id", "sequence_number", name="uq_message_sequence"),
        sa.Index("ix_messages_conversation_sequence", "conversation_id", "sequence_number"),
        sa.CheckConstraint(
            "role IS NULL OR role IN " + str(MESSAGE_ROLES),
            name="valid_role",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Per-conversation ordinal. Ordering never relies on timestamps, which can
    # collide; see MessageRepository.add_items for how this is allocated.
    sequence_number: Mapped[int] = mapped_column(sa.Integer, nullable=False)

    role: Mapped[str | None] = mapped_column(sa.String(20), nullable=True)
    item_type: Mapped[str] = mapped_column(sa.String(32), nullable=False, default="message")

    # Human-readable projection. NULL when the item carries no displayable text.
    content: Mapped[str | None] = mapped_column(sa.Text, nullable=True)

    # The canonical SDK item. JSON is portable: JSON on SQLite, JSONB-able on PG.
    raw_item: Mapped[dict[str, Any]] = mapped_column(sa.JSON, nullable=False)

    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow, nullable=False)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Message {self.sequence_number} {self.role or self.item_type}>"


class UserProfile(Base, TimestampMixin):
    """Structured, stable identity. One row per user.

    Deliberately narrow. The profile answers "who is this person" with a few
    frequently-used fields; it is not a dumping ground for every memory. A
    field is profile-worthy only if it is singular, slow-changing and useful on
    almost any request. Everything else belongs in `memories`.

    Every field is nullable and starts empty: nothing here is ever invented,
    only recorded from what the user actually said.
    """

    __tablename__ = "user_profiles"

    user_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True), primary_key=True, default=DEFAULT_USER_ID
    )
    display_name: Mapped[str | None] = mapped_column(sa.String(120), nullable=True)
    occupation: Mapped[str | None] = mapped_column(sa.String(160), nullable=True)
    location: Mapped[str | None] = mapped_column(sa.String(160), nullable=True)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<UserProfile {self.display_name!r} {self.occupation!r}>"


class Memory(Base, TimestampMixin):
    """One distilled, durable fact about the user.

    Not a message and not a summary of a conversation: a single standalone
    statement that stays useful long after the conversation that produced it
    has been forgotten.
    """

    __tablename__ = "memories"
    __table_args__ = (
        sa.Index("ix_memories_user_status", "user_id", "status"),
        sa.Index("ix_memories_user_category", "user_id", "category"),
        # Exact-duplicate protection at the storage layer, so a race between two
        # writers cannot produce two identical active facts.
        sa.Index(
            "uq_memories_active_normalized",
            "user_id",
            "category",
            "normalized_content",
            unique=True,
            sqlite_where=sa.text("status = 'active'"),
            postgresql_where=sa.text("status = 'active'"),
        ),
        sa.CheckConstraint("importance >= 0.0 AND importance <= 1.0", name="importance_range"),
        sa.CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="confidence_range"),
        # The enums are enforced in the tool schema, the Pydantic layer and here.
        # A row can only ever hold a vocabulary value, whatever wrote it.
        sa.CheckConstraint(
            "category IN " + str(tuple(c.value for c in MemoryCategory)), name="valid_category"
        ),
        sa.CheckConstraint(
            "status IN " + str(tuple(s.value for s in MemoryStatus)), name="valid_status"
        ),
        sa.CheckConstraint(
            "source IN " + str(tuple(s.value for s in MemorySource)), name="valid_source"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True), default=DEFAULT_USER_ID, nullable=False
    )

    category: Mapped[str] = mapped_column(sa.String(32), nullable=False)
    content: Mapped[str] = mapped_column(sa.Text, nullable=False)
    # Casefolded, punctuation-stripped form used for deterministic duplicate
    # detection without spending a model call.
    normalized_content: Mapped[str] = mapped_column(sa.Text, nullable=False)

    importance: Mapped[float] = mapped_column(sa.Float, default=0.5, nullable=False)
    confidence: Mapped[float] = mapped_column(sa.Float, default=0.7, nullable=False)

    source: Mapped[str] = mapped_column(
        sa.String(32), default=MemorySource.explicit_user.value, nullable=False
    )
    status: Mapped[str] = mapped_column(
        sa.String(16), default=MemoryStatus.active.value, nullable=False
    )

    # Provenance: lets us answer "why do you remember this?" later. Nullable
    # because a memory added directly through the CLI has no source message.
    # ON DELETE SET NULL: deleting a conversation must not delete what was
    # learned from it, because memory outlives conversation history.
    source_conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_message_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    # Set when this memory replaced an older one, preserving the chain.
    supersedes_memory_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("memories.id", ondelete="SET NULL"),
        nullable=True,
    )
    # Set on a memory that was folded into another as a restatement.
    #
    # Deliberately a separate column from `supersedes_memory_id`, and pointing
    # the other way. "Replaced because the fact changed" and "merged because it
    # said the same thing twice" are different events with different meanings
    # for the user, and one column carrying both would make them
    # indistinguishable the moment anyone asked what happened.
    consolidated_into_memory_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("memories.id", ondelete="SET NULL"),
        nullable=True,
    )

    last_accessed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    access_count: Mapped[int] = mapped_column(sa.Integer, default=0, nullable=False)
    # When the *user* last restated or reaffirmed this fact. Deliberately
    # separate from `last_accessed_at`: Bhishma retrieving a memory says
    # nothing about whether it is still true, and treating a read as
    # confirmation would keep stale facts alive forever simply because they
    # kept being injected.
    last_confirmed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)

    @property
    def is_active(self) -> bool:
        return self.status == MemoryStatus.active.value

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Memory {self.category} {self.content[:40]!r} {self.status}>"


class MemoryEmbedding(Base, TimestampMixin):
    """The vector for one memory, plus the identity of the space it lives in.

    A separate table rather than columns on `memories` for two reasons: a
    memory is perfectly valid without an embedding (lexical retrieval still
    finds it), and the vector is large enough that loading it on every
    ordinary memory query would be waste.
    """

    __tablename__ = "memory_embeddings"
    __table_args__ = (
        # One vector per memory. Re-embedding replaces it rather than
        # accumulating rows, so the table cannot silently grow unbounded.
        sa.UniqueConstraint("memory_id", name="uq_memory_embeddings_memory"),
        sa.Index("ix_memory_embeddings_model", "provider", "model", "dimensions"),
        sa.CheckConstraint("dimensions > 0", name="positive_dimensions"),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    # Deleting a memory takes its vector with it: an orphaned embedding is
    # never useful and would only be a leak of forgotten content.
    memory_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("memories.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Vectors from different providers, models or widths are not comparable.
    # Recording the space makes an incompatible embedding detectable instead
    # of silently producing meaningless similarity scores.
    provider: Mapped[str] = mapped_column(sa.String(32), nullable=False)
    model: Mapped[str] = mapped_column(sa.String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(sa.Integer, nullable=False)

    # Packed little-endian float32. See app/memory/embeddings/vectors.py for
    # why this rather than JSON.
    embedding: Mapped[bytes] = mapped_column(sa.LargeBinary, nullable=False)

    # Hash of the normalised content this vector was built from. If it still
    # matches the memory, the vector is current and no request is needed.
    content_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)

    def matches_space(self, provider: str, model: str, dimensions: int) -> bool:
        return (
            self.provider == provider
            and self.model == model
            and self.dimensions == dimensions
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<MemoryEmbedding {self.memory_id} {self.model}/{self.dimensions}>"


class ConversationSummary(Base, TimestampMixin):
    """The compressed representation of the older part of one conversation.

    Derived state, never a source of truth. The raw messages it describes are
    still in `messages` and are never touched; if this row is wrong it is
    regenerated, not repaired.

    One row per conversation. Summarisation is incremental — each checkpoint
    rewrites this row from the previous summary plus the newly-covered
    messages — so history here would be a log of drafts, not something anyone
    would read.
    """

    __tablename__ = "conversation_summaries"
    __table_args__ = (
        sa.UniqueConstraint("conversation_id", name="uq_conversation_summary"),
        sa.CheckConstraint("covered_through_sequence >= 0", name="valid_coverage"),
        sa.CheckConstraint("source_message_count >= 0", name="valid_source_count"),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    # CASCADE: a summary of a deleted conversation is meaningless, and keeping
    # it would leave conversation content behind after the user deleted it.
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # The structured payload (ConversationSummaryData). JSON rather than a
    # column per field: the shape is expected to evolve, and `schema_version`
    # is what makes an old payload recognisable rather than misread.
    data: Mapped[dict[str, Any]] = mapped_column(sa.JSON, nullable=False)

    # Denormalised for cheap listing and for the conversation-details view,
    # which should not have to parse JSON to show a heading.
    overview: Mapped[str] = mapped_column(sa.Text, nullable=False, default="")
    current_goal: Mapped[str | None] = mapped_column(sa.Text, nullable=True)

    # Exactly how far the summary reaches. Messages with a sequence number at
    # or below this are represented by the summary; everything after it is
    # still sent raw. Without this marker the next checkpoint could not tell
    # what it had already covered, and would either re-summarise material or
    # skip it silently.
    covered_through_sequence: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)
    source_message_count: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)

    schema_version: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=1)
    # How many checkpoints have contributed to this summary. Diagnostic only.
    revision: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=1)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<ConversationSummary {self.conversation_id} "
            f"through={self.covered_through_sequence}>"
        )


# What a conversation fact is *for*, kept separate from long-term memory
# categories on purpose: these describe the work, not the person.
FACT_KINDS = ("identifier", "technical", "constraint", "state", "other")


class ConversationFact(Base, TimestampMixin):
    """One precise, conversation-local detail.

    The reason this table exists rather than a longer summary: identifiers do
    not survive paraphrase. "The property ID is 35658" compressed into prose
    becomes "a property ID was discussed", and the number — the only part that
    mattered — is gone. Facts are stored verbatim and rendered verbatim.

    These are emphatically **not** long-term memories. "The failing endpoint is
    /api/v1/chat" is true of a debugging session, not of the user, and writing
    it into `memories` would contaminate a store that is supposed to outlive
    every conversation. Nothing in this module writes to `memories`.
    """

    __tablename__ = "conversation_facts"
    __table_args__ = (
        # Deterministic deduplication at the storage layer: a checkpoint that
        # re-extracts the same fact updates it rather than adding a twin.
        sa.UniqueConstraint(
            "conversation_id", "normalized_content", name="uq_conversation_fact"
        ),
        sa.Index("ix_conversation_facts_conversation", "conversation_id"),
        sa.CheckConstraint("importance >= 0.0 AND importance <= 1.0", name="fact_importance_range"),
        sa.CheckConstraint("kind IN " + str(FACT_KINDS), name="valid_fact_kind"),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    # CASCADE, unlike memories' SET NULL. A conversation fact has no meaning
    # outside its conversation, so it should not outlive it.
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )

    content: Mapped[str] = mapped_column(sa.Text, nullable=False)
    normalized_content: Mapped[str] = mapped_column(sa.Text, nullable=False)
    kind: Mapped[str] = mapped_column(sa.String(24), nullable=False, default="other")

    importance: Mapped[float] = mapped_column(sa.Float, nullable=False, default=0.5)
    # A pinned fact is included in every turn regardless of the current
    # question. Reserved for the handful of things that change how any answer
    # should be written ("production target is Windows").
    pinned: Mapped[bool] = mapped_column(sa.Boolean, nullable=False, default=False)

    # Where in the conversation it was first seen; used to retire a fact that
    # a later checkpoint has superseded.
    first_seen_sequence: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)
    last_seen_sequence: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<ConversationFact {self.kind} {self.content[:40]!r}>"


# --- knowledge index -------------------------------------------------------
#
# A fourth store, and the reason it is separate from the other three is worth
# stating: `memories` hold what Bhishma distilled and may decay, revise or
# supersede; these tables hold what the *user wrote*, and the only authority
# over them is the filesystem. Nothing here is ever edited by the application.
# A row exists because a file said so, and disappears when the file does.
#
# The ORM classes carry a `Row` suffix because `KnowledgeDocument` and
# `KnowledgeChunk` already name the pydantic models in `app/knowledge/`. Two
# different things sharing a name across one codebase costs more confusion
# than a suffix costs elegance.


class KnowledgeDocumentRow(Base, TimestampMixin):
    """One indexed Markdown file.

    Identity is `relative_path`, not the primary key: the path is what the
    filesystem and the database both know a document by, and it is stable
    across a re-index. The UUID exists only so foreign keys are uniform with
    the rest of the schema.
    """

    __tablename__ = "knowledge_documents"
    __table_args__ = (
        # POSIX-relative and unique. A second row for the same file would mean
        # two sets of chunks competing for the same retrieval slot.
        sa.UniqueConstraint("relative_path", name="uq_knowledge_documents_path"),
        sa.Index("ix_knowledge_documents_category", "category"),
        sa.CheckConstraint("size_bytes >= 0", name="valid_size"),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)

    # `projects/bhishma.md`. Never an absolute path: the index must survive
    # the project folder being moved or the same repository being opened on
    # another machine.
    relative_path: Mapped[str] = mapped_column(sa.String(500), nullable=False)
    filename: Mapped[str] = mapped_column(sa.String(255), nullable=False)
    stem: Mapped[str] = mapped_column(sa.String(255), nullable=False)
    category: Mapped[str] = mapped_column(sa.String(120), nullable=False)

    # The Step 2 hash of the whole file. Compared first on every sync, so an
    # unchanged document costs one string comparison rather than a diff.
    content_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)

    # When this document last completed a sync. Distinct from `updated_at`,
    # which moves only when a column actually changes: a document verified as
    # unchanged has still been looked at, and knowing when is useful.
    last_indexed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)

    chunks: Mapped[list[KnowledgeChunkRow]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="KnowledgeChunkRow.chunk_index",
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<KnowledgeDocumentRow {self.relative_path}>"


class KnowledgeChunkRow(Base, TimestampMixin):
    """One retrievable section of an indexed document.

    Holds both hashes on purpose. `document_hash` records which version of the
    file produced this chunk; `chunk_hash` records the version of this
    section. The first answers "is the file stale?", the second answers "is
    this vector stale?", and those are different questions.
    """

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        # The Step 3 identifier, stable across re-chunking. Unique globally
        # because it already contains the document path.
        sa.UniqueConstraint("chunk_id", name="uq_knowledge_chunks_chunk_id"),
        sa.Index("ix_knowledge_chunks_document", "document_id"),
        sa.Index("ix_knowledge_chunks_hash", "chunk_hash"),
        sa.CheckConstraint("chunk_index >= 0", name="valid_chunk_index"),
        sa.CheckConstraint("token_estimate >= 0", name="valid_token_estimate"),
        # Both null (a document with no line information) or both present and
        # ordered. One constraint rather than two, so a half-populated range
        # cannot be stored.
        sa.CheckConstraint(
            "(start_line IS NULL AND end_line IS NULL) "
            "OR (start_line >= 1 AND end_line >= start_line)",
            name="valid_line_range",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    chunk_id: Mapped[str] = mapped_column(sa.String(64), nullable=False)

    document_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)

    # JSON rather than the joined string, because the structure is usable and
    # the string is not: retrieval can filter to a parent heading, and a
    # breadcrumb can be rebuilt from a list but a list cannot be recovered
    # from a breadcrumb once a heading contains the separator.
    heading_path: Mapped[list[str]] = mapped_column(sa.JSON, nullable=False, default=list)
    # Denormalised for display and lexical search. Derived, never authoritative.
    heading_trail: Mapped[str] = mapped_column(sa.Text, nullable=False, default="")

    content: Mapped[str] = mapped_column(sa.Text, nullable=False)
    # The exact text that was sent to the embedding provider. Derivable from
    # `content` and the heading path today, and stored anyway: if the
    # derivation ever changes, this is what makes the existing vectors
    # detectably built from something else rather than silently wrong.
    contextual_content: Mapped[str] = mapped_column(sa.Text, nullable=False)

    chunk_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    document_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)

    start_line: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    end_line: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    token_estimate: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)

    is_split: Mapped[bool] = mapped_column(sa.Boolean, nullable=False, default=False)
    is_oversized: Mapped[bool] = mapped_column(sa.Boolean, nullable=False, default=False)

    document: Mapped[KnowledgeDocumentRow] = relationship(back_populates="chunks")
    embedding: Mapped[KnowledgeEmbedding | None] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<KnowledgeChunkRow {self.chunk_id[:12]} {self.heading_trail!r}>"


class KnowledgeEmbedding(Base, TimestampMixin):
    """The vector for one knowledge chunk.

    Deliberately not `memory_embeddings`. The two tables have the same shape
    and entirely different lifecycles: a memory vector follows a fact that
    decays and is superseded, a knowledge vector follows a file on disk. A
    shared table would need a nullable foreign key to each and a discriminator
    column, and would make "delete every knowledge vector and re-embed"
    dangerous instead of routine.
    """

    __tablename__ = "knowledge_embeddings"
    __table_args__ = (
        sa.UniqueConstraint("knowledge_chunk_id", name="uq_knowledge_embeddings_chunk"),
        sa.Index("ix_knowledge_embeddings_model", "provider", "model", "dimensions"),
        sa.CheckConstraint("dimensions > 0", name="positive_dimensions"),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid(as_uuid=True), primary_key=True, default=new_uuid)
    knowledge_chunk_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid(as_uuid=True),
        sa.ForeignKey("knowledge_chunks.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Which vector space this belongs to. Vectors from different providers,
    # models or widths are not comparable, and comparing them anyway produces
    # confident nonsense rather than an error.
    provider: Mapped[str] = mapped_column(sa.String(32), nullable=False)
    model: Mapped[str] = mapped_column(sa.String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(sa.Integer, nullable=False)

    # Packed little-endian float32; see app/embeddings/vectors.py.
    embedding: Mapped[bytes] = mapped_column(sa.LargeBinary, nullable=False)

    # The `chunk_hash` of the chunk version this vector was built from. Equal
    # means current; different means the section was edited and the vector
    # describes text that no longer exists.
    content_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    embedded_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False, default=utcnow)

    chunk: Mapped[KnowledgeChunkRow] = relationship(back_populates="embedding")

    def matches_space(self, provider: str, model: str, dimensions: int) -> bool:
        return (
            self.provider == provider
            and self.model == model
            and self.dimensions == dimensions
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<KnowledgeEmbedding {self.knowledge_chunk_id} "
            f"{self.model}/{self.dimensions}>"
        )
