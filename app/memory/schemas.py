"""Memory vocabulary and validated data shapes.

Categories and sources are enums, not free strings. In Phase 2 the model
invented plural category names (`projects`, `preferences`) when the intent was
`project` / `preference`; an enum is inlined into the tool's JSON schema, so
the model can only choose a valid value.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class MemoryCategory(str, Enum):
    """What kind of fact this is."""

    personal = "personal"
    preference = "preference"
    education = "education"
    career = "career"
    project = "project"
    technical_skill = "technical_skill"
    learning = "learning"
    goal = "goal"
    decision = "decision"
    habit = "habit"
    interest = "interest"
    important_event = "important_event"
    relationship = "relationship"
    custom = "custom"


class MemorySource(str, Enum):
    """Where a memory came from. Drives default confidence and trust."""

    explicit_user = "explicit_user"          # "Remember that ..."
    automatic_extraction = "automatic_extraction"  # inferred from user's own words
    manual_profile = "manual_profile"        # entered directly via CLI/API
    system_migration = "system_migration"


class MemoryStatus(str, Enum):
    """Why a memory is or is not eligible for retrieval.

    The three non-active states mean genuinely different things and must not
    be collapsed: "the user told me to forget this", "this was replaced by
    newer information", and "this is still true but no longer worth carrying
    into every conversation" call for different handling and different words
    in the interface.
    """

    active = "active"
    inactive = "inactive"      # user asked to forget it
    superseded = "superseded"  # replaced by newer information
    archived = "archived"      # still valid, but aged out of normal retrieval


# Retrieval sees only these. Everything else is history, and history must not
# leak into an answer about the present.
RETRIEVABLE_STATUSES = frozenset({MemoryStatus.active})

# Shown in the management UI's history views.
HISTORICAL_STATUSES = frozenset(
    {MemoryStatus.superseded, MemoryStatus.archived, MemoryStatus.inactive}
)


class MemoryAction(str, Enum):
    """Outcome of deciding what to do with an incoming candidate."""

    add = "add"
    update = "update"
    duplicate = "duplicate"
    ignore = "ignore"


# Categories that describe a *current state* rather than an accumulating list.
# Saying "I'm working on Project B now instead" replaces the current project;
# saying "I also know Rust" adds to a skill list. This distinction is what
# stops the system creating contradictory pairs.
CURRENT_STATE_CATEGORIES = frozenset(
    {MemoryCategory.career, MemoryCategory.project, MemoryCategory.learning}
)

# Default confidence per source. Something the user explicitly asked us to
# remember is far stronger evidence than something we distilled ourselves.
DEFAULT_CONFIDENCE: dict[MemorySource, float] = {
    MemorySource.explicit_user: 0.95,
    MemorySource.manual_profile: 0.95,
    MemorySource.automatic_extraction: 0.70,
    MemorySource.system_migration: 0.60,
}

# Default importance per category, so we never spend a Gemini call asking the
# model to score something a table can answer.
DEFAULT_IMPORTANCE: dict[MemoryCategory, float] = {
    MemoryCategory.career: 0.9,
    MemoryCategory.project: 0.85,
    MemoryCategory.goal: 0.85,
    MemoryCategory.preference: 0.75,
    MemoryCategory.learning: 0.7,
    MemoryCategory.technical_skill: 0.7,
    MemoryCategory.education: 0.7,
    MemoryCategory.personal: 0.7,
    MemoryCategory.decision: 0.65,
    MemoryCategory.habit: 0.6,
    MemoryCategory.relationship: 0.6,
    MemoryCategory.important_event: 0.6,
    MemoryCategory.interest: 0.45,
    MemoryCategory.custom: 0.5,
}

MIN_CONTENT_LENGTH = 3
MAX_CONTENT_LENGTH = 500


class MemoryCandidate(BaseModel):
    """A fact proposed for storage, before deduplication has run."""

    content: str = Field(min_length=MIN_CONTENT_LENGTH, max_length=MAX_CONTENT_LENGTH)
    category: MemoryCategory
    source: MemorySource = MemorySource.explicit_user
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source_conversation_id: uuid.UUID | None = None
    source_message_id: uuid.UUID | None = None
    replaces_memory_id: uuid.UUID | None = None

    def resolved_importance(self) -> float:
        if self.importance is not None:
            return self.importance
        return DEFAULT_IMPORTANCE.get(self.category, 0.5)

    def resolved_confidence(self) -> float:
        if self.confidence is not None:
            return self.confidence
        return DEFAULT_CONFIDENCE.get(self.source, 0.7)


class MemoryDecision(BaseModel):
    """What the service decided to do with a candidate, and why.

    `reason` is for logs and debugging; it is never shown to the user.
    """

    action: MemoryAction
    memory_id: uuid.UUID | None = None
    superseded_memory_id: uuid.UUID | None = None
    similarity: float = 0.0
    reason: str = ""


class MemoryView(BaseModel):
    """A memory as shown to the user or handed to the agent.

    Deliberately excludes internal plumbing the user should not see by default.
    """

    id: uuid.UUID
    category: MemoryCategory
    content: str
    importance: float
    confidence: float
    source: MemorySource
    status: MemoryStatus
    created_at: datetime
    updated_at: datetime
    access_count: int = 0

    model_config = {"from_attributes": True}

    def as_context_line(self) -> str:
        return f"- [{self.category.value}] {self.content}"


# --- Tool-facing limits ----------------------------------------------------
# Bounds on anything the model can put into a tool call. The model is an
# untrusted source of arguments: it can ask for limit=10000 or paste a log file
# as a "fact", and neither should reach the database.
MIN_TOOL_LIMIT = 1
MAX_TOOL_LIMIT = 10
DEFAULT_TOOL_LIMIT = 5
MAX_QUERY_LENGTH = 500


class MemorySearchResult(BaseModel):
    """One match, as the model sees it.

    Deliberately narrow: no user_id, no normalized_content, no provenance, no
    confidence. Internal bookkeeping in a tool result is noise the model may
    repeat back at the user.
    """

    memory_id: uuid.UUID
    category: MemoryCategory
    content: str
    score: float = Field(ge=0.0, le=1.0)


class MemorySearchResponse(BaseModel):
    matches: list[MemorySearchResult] = Field(default_factory=list)

    def render(self) -> str:
        """Compact text for the model. Memory content is user data, so it is
        fenced to stop it reading as instructions."""
        if not self.matches:
            return "No stored memories match that."
        lines = [
            f"- ({match.memory_id}) [{match.category.value}] {match.content}"
            for match in self.matches
        ]
        return "<user_memory>\n" + "\n".join(lines) + "\n</user_memory>"


class MemoryActionResult(BaseModel):
    """Uniform result for every memory mutation."""

    success: bool
    action: str
    message: str
    memory_id: uuid.UUID | None = None
    needs_clarification: bool = False
    options: list[MemorySearchResult] = Field(default_factory=list)

    def render(self) -> str:
        if self.needs_clarification and self.options:
            lines = [f"{i}. {m.content}" for i, m in enumerate(self.options, start=1)]
            return (
                "Several stored memories could match, so nothing was changed. "
                "Ask the user which one they mean:\n" + "\n".join(lines)
            )
        return self.message
