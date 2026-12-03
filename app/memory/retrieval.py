"""Memory retrieval and ranking.

Phase 4 ships one retriever: keyword matching plus a transparent score. It is
deliberately simple and fully testable — no embeddings, no vector database.
Phase 8 adds `EmbeddingRetriever` / `HybridRetriever` behind the same protocol
and nothing else in the codebase changes.
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from app.database.models import Memory
from app.memory.normalization import content_tokens, similarity
from app.memory.schemas import MemoryCategory, MemoryView

logger = logging.getLogger(__name__)

# Relative weight of each signal. They sum to 1.0 so a score is readable as
# "how relevant, 0 to 1" rather than an arbitrary magnitude.
WEIGHT_TEXT = 0.50
WEIGHT_IMPORTANCE = 0.20
WEIGHT_CONFIDENCE = 0.15
WEIGHT_RECENCY = 0.10
WEIGHT_USAGE = 0.05

# A memory loses half its recency contribution every 60 days. Old facts stay
# retrievable, they just stop outranking fresh ones on a tie.
RECENCY_HALF_LIFE_DAYS = 60.0

# Below this, a memory is noise for this query and is not injected at all.
MIN_RELEVANCE = 0.15

# Preferences describe *how* the user wants to be helped, so they stay relevant
# to any substantive request even when no word overlaps ("explain decorators"
# shares nothing with "prefers practical examples"). Every other category must
# earn its place with a real keyword match, which is what stops a question like
# "what is 2 + 2?" dragging in unrelated personal facts.
ALWAYS_RELEVANT_CATEGORIES = frozenset({"preference"})
ALWAYS_RELEVANT_FLOOR = 0.35

# ...but only preferences about *how to answer*.
#
# Phase 5 gave the floor to every preference, which was fine while retrieval
# was lexical and rarely surfaced them. Semantic retrieval makes the flaw
# obvious: "prefers spicy food" would be injected into "explain Python
# decorators", because a blanket floor says every preference is relevant to
# everything. A preference about explanation style genuinely does apply to any
# request; a preference about food applies to questions about food, and has to
# earn its place like any other fact.
BROAD_PREFERENCE_MARKERS = frozenset(
    {
        "explanation", "explanations", "explain", "explaining",
        "answer", "answers", "reply", "replies", "response", "responses",
        "detail", "details", "detailed", "depth", "thorough", "concise",
        "brief", "short", "terse", "verbose", "wordy", "length",
        "example", "examples", "practical", "hands", "handson", "concrete",
        "exercise", "exercises", "analogy", "analogies", "walkthrough",
        "step", "steps", "simple", "plain", "technical", "jargon",
        "tone", "format", "bullet", "bullets", "summary", "summaries",
        "code", "snippet", "snippets", "teaching", "taught", "understand",
        "english", "language", "beginner", "advanced",
    }
)


def is_broad_preference(memory: Memory) -> bool:
    """Does this preference describe how Bhishma should communicate?

    Only those are relevant to every request. Everything else, including other
    preferences, has to actually match the query.
    """
    if memory.category not in ALWAYS_RELEVANT_CATEGORIES:
        return False
    return bool(content_tokens(memory.content) & BROAD_PREFERENCE_MARKERS)


@dataclass(frozen=True, slots=True)
class ScoredMemory:
    """A memory with its relevance score and the signals behind it.

    The components are kept for diagnostics and tests: when a ranking looks
    wrong, "which signal caused this?" is the only useful question, and it
    cannot be answered from a single fused number. They are never shown to a
    user or sent to the model.
    """

    memory: Memory
    score: float
    text_score: float
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    matched_exact: bool = False

    def to_view(self) -> MemoryView:
        return MemoryView.model_validate(
            {
                "id": self.memory.id,
                "category": self.memory.category,
                "content": self.memory.content,
                "importance": self.memory.importance,
                "confidence": self.memory.confidence,
                "source": self.memory.source,
                "status": self.memory.status,
                "created_at": self.memory.created_at,
                "updated_at": self.memory.updated_at,
                "access_count": self.memory.access_count,
            }
        )


@runtime_checkable
class MemoryRetriever(Protocol):
    """Chooses which stored memories are relevant to a message."""

    async def search(
        self,
        query: str,
        *,
        limit: int,
        category: MemoryCategory | None = None,
    ) -> list[ScoredMemory]:
        ...


def _recency_score(moment: datetime | None, *, now: datetime | None = None) -> float:
    """1.0 for something updated just now, decaying smoothly toward 0."""
    if moment is None:
        return 0.0
    now = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    age_days = max((now - moment).total_seconds() / 86_400.0, 0.0)
    return 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)


def _usage_score(access_count: int) -> float:
    """Frequently used memories rank slightly higher, with saturation.

    Logarithmic so a memory used 100 times does not permanently dominate one
    used 5 times.
    """
    return min(math.log1p(max(access_count, 0)) / math.log(21), 1.0)


def score_memory(
    memory: Memory,
    query: str,
    *,
    category: MemoryCategory | None = None,
    now: datetime | None = None,
) -> ScoredMemory:
    """Combine every signal into one interpretable 0–1 relevance score."""
    text = similarity(memory.content, query) if query.strip() else 0.0

    # A query naming the category is strong evidence on its own; without it a
    # "what are my projects?" question would score every project low because
    # the words do not overlap.
    if category is not None and memory.category == category.value:
        text = max(text, 0.6)

    if is_broad_preference(memory):
        text = max(text, ALWAYS_RELEVANT_FLOOR)

    score = (
        WEIGHT_TEXT * text
        + WEIGHT_IMPORTANCE * memory.importance
        + WEIGHT_CONFIDENCE * memory.confidence
        + WEIGHT_RECENCY * _recency_score(memory.updated_at, now=now)
        + WEIGHT_USAGE * _usage_score(memory.access_count)
    )
    return ScoredMemory(memory=memory, score=round(score, 4), text_score=round(text, 4))


class KeywordRetriever:
    """SQL prefilter on normalized text, then scoring in Python."""

    def __init__(self, repository, *, min_relevance: float = MIN_RELEVANCE) -> None:
        self._repository = repository
        self._min_relevance = min_relevance

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: MemoryCategory | None = None,
        require_text_match: bool = False,
    ) -> list[ScoredMemory]:
        """Rank memories for a query.

        `require_text_match` separates the two very different callers:

        * Automatic context injection passes True. A memory is only injected
          if the query actually touches it (or it is an always-relevant
          preference), so ordinary questions do not drag in personal trivia.
        * The `search_memory` tool passes False. There the user has explicitly
          asked what we know, so falling back to the most important memories is
          helpful rather than intrusive.
        """
        tokens = sorted(content_tokens(query))
        rows = await self._repository.search(tokens, category=category, limit=200)

        # Preferences are relevant regardless of wording, so fetch them even
        # when no keyword matched.
        if category is None:
            seen = {row.id for row in rows}
            for always in ALWAYS_RELEVANT_CATEGORIES:
                extra = await self._repository.list(
                    category=MemoryCategory(always), limit=50
                )
                rows.extend(row for row in extra if row.id not in seen)

        if not rows and tokens and not require_text_match:
            # Explicit search with no keyword hit: fall back to what matters
            # most, so an unusually phrased question still gets an answer.
            rows = await self._repository.search([], category=category, limit=50)

        scored = [score_memory(row, query, category=category) for row in rows]
        relevant = [
            item
            for item in scored
            if item.score >= self._min_relevance
            and (not require_text_match or item.text_score > 0.0)
        ]
        relevant.sort(key=lambda item: item.score, reverse=True)
        return relevant[:limit]


def build_context_block(memories: list[MemoryView]) -> str:
    """Render memories for the agent prompt, grouped and labelled.

    Format matches the project spec: one line per memory, category tagged, no
    ids, scores or timestamps. Internal metadata in the prompt invites the
    model to repeat it back at the user.
    """
    if not memories:
        return ""
    lines = [memory.as_context_line() for memory in memories]
    return "\n".join(lines)


def used_memory_ids(scored: list[ScoredMemory]) -> list[uuid.UUID]:
    return [item.memory.id for item in scored]
