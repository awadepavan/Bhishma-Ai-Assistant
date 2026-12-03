"""Hybrid memory retrieval: lexical and semantic signals, fused.

Why both
--------
Neither signal is sufficient on its own.

Lexical matching cannot see through paraphrase. "How do I learn best?" shares
no words with "prefers hands-on practical examples", so the memory that most
directly answers the question scores zero.

Semantic matching cannot see exact identity. Every sentence about a project
looks alike to an embedding, so "Bhishma" and "Project B" sit close together
while being entirely different facts — and a query naming one will happily
surface the other.

So lexical keeps names, frameworks and places precise, semantic carries
meaning, and the score below combines them with the structural signals the
database already holds. Implements the same `MemoryRetriever` protocol as the
Phase 4 keyword retriever, so no consumer changes.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from app.database.models import Memory
from app.memory.embeddings.service import EmbeddingService
from app.memory.embeddings.vectors import cosine_similarity
from app.memory.normalization import content_tokens, similarity
from app.memory.retrieval import (
    ALWAYS_RELEVANT_FLOOR,
    ScoredMemory,
    _recency_score,
    _usage_score,
    is_broad_preference,
)
from app.memory.schemas import MemoryCategory, MemoryStatus
from app.memory.semantic import distinguishing_terms

logger = logging.getLogger(__name__)

# Weights sum to 1.0, so a final score still reads as "how relevant, 0 to 1".
#
# Semantic carries the most weight because meaning is what lexical matching
# gets wrong, but it does not dominate: it is the signal most prone to
# confident nonsense, and the exact-match boost below exists precisely because
# it cannot be trusted with names.
WEIGHT_SEMANTIC = 0.34
WEIGHT_LEXICAL = 0.26
WEIGHT_IMPORTANCE = 0.14
WEIGHT_CONFIDENCE = 0.10
WEIGHT_RECENCY = 0.07
WEIGHT_CATEGORY = 0.05
WEIGHT_USAGE = 0.04

# Added when the query names something the memory names too — a project,
# framework or place. Large enough to lift an exact hit above a merely
# plausible one, because "what do you remember about Bhishma?" must return the
# Bhishma memory whatever the vectors think.
EXACT_MATCH_BOOST = 0.25

# Retuned for hybrid scoring rather than inherited from the lexical retriever.
# The lexical threshold of 0.15 assumed text carried half the weight; here it
# carries a quarter, and the floor has to account for a memory that is
# semantically relevant while sharing no words at all.
HYBRID_MIN_RELEVANCE = 0.22

# The minimum semantic-or-lexical signal a memory needs before it may be
# injected into a conversation automatically.
#
# A separate gate from the score above, and the more important of the two.
# Importance, confidence and recency together contribute roughly 0.24 to every
# memory regardless of the query, which is already past the score threshold —
# so a fused score alone would qualify every stored fact for every question.
# Structural signals should decide the *order* of relevant memories, never
# whether an irrelevant one is relevant.
#
# Applied only to automatic injection. An explicit search is the user asking
# what Bhishma knows, where a weak match is still a useful answer; an
# unprompted injection has to earn its place.
MIN_INJECTION_SIGNAL = 0.20


@dataclass(frozen=True, slots=True)
class RetrievalStats:
    """What a retrieval did. Counts only — never content, never vectors."""

    mode: str
    semantic_candidates: int = 0
    lexical_candidates: int = 0
    merged_candidates: int = 0
    returned: int = 0
    fell_back: bool = False

    def as_log_fields(self) -> dict[str, object]:
        return {
            "retrieval_mode": self.mode,
            "semantic_candidates": self.semantic_candidates,
            "lexical_candidates": self.lexical_candidates,
            "merged_candidates": self.merged_candidates,
            "memories_returned": self.returned,
            "retrieval_fell_back": self.fell_back,
        }


def exact_term_overlap(query: str, content: str) -> bool:
    """Does the query name something this memory also names?

    Compared over distinguishing terms — proper nouns and identifiers — rather
    than all words, so "what am I building?" does not count as an exact match
    on every memory containing "building".
    """
    query_terms = distinguishing_terms(query)
    if not query_terms:
        return False
    return bool(query_terms & distinguishing_terms(content))


def _lexical_signal(
    memory: Memory, query: str, *, category: MemoryCategory | None
) -> float:
    """Word-overlap relevance, with the Phase 4/5 category and preference rules."""
    score = similarity(memory.content, query) if query.strip() else 0.0
    if category is not None and memory.category == category.value:
        score = max(score, 0.6)
    if is_broad_preference(memory):
        score = max(score, ALWAYS_RELEVANT_FLOOR)
    return score


def fuse_score(
    memory: Memory,
    *,
    semantic: float,
    lexical: float,
    category: MemoryCategory | None,
    exact: bool,
    now: datetime | None = None,
    semantic_available: bool,
) -> float:
    """Combine every signal into one 0-1 relevance score.

    When semantic scoring is unavailable its weight is given to lexical rather
    than left as zero. Otherwise every memory would lose the same 0.34 and the
    whole result set would sink below the threshold — turning "embeddings are
    down" into "Bhishma remembers nothing", which is exactly the failure this
    design is meant to avoid.
    """
    if semantic_available:
        semantic_weight = WEIGHT_SEMANTIC
        lexical_weight = WEIGHT_LEXICAL
    else:
        semantic_weight = 0.0
        lexical_weight = WEIGHT_SEMANTIC + WEIGHT_LEXICAL

    category_signal = (
        1.0 if category is not None and memory.category == category.value else 0.0
    )

    score = (
        semantic_weight * semantic
        + lexical_weight * lexical
        + WEIGHT_IMPORTANCE * memory.importance
        + WEIGHT_CONFIDENCE * memory.confidence
        + WEIGHT_RECENCY * _recency_score(memory.updated_at, now=now)
        + WEIGHT_CATEGORY * category_signal
        + WEIGHT_USAGE * _usage_score(memory.access_count)
    )
    if exact:
        score += EXACT_MATCH_BOOST
    return min(score, 1.0)


class HybridMemoryRetriever:
    """Lexical and semantic candidates, fused into one ranking.

    Degrades on its own: with no embedding service, no query vector, or no
    stored vectors, it behaves as a lexical retriever with retuned weights.
    """

    def __init__(
        self,
        repository,
        *,
        session,
        embeddings: EmbeddingService | None = None,
        min_relevance: float = HYBRID_MIN_RELEVANCE,
        candidate_pool: int = 200,
    ) -> None:
        self._repository = repository
        self._session = session
        self._embeddings = embeddings
        self._min_relevance = min_relevance
        self._candidate_pool = candidate_pool
        self.last_stats = RetrievalStats(mode="hybrid")

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: MemoryCategory | None = None,
        require_text_match: bool = False,
    ) -> list[ScoredMemory]:
        """Rank memories for a query.

        `require_text_match` keeps the Phase 5 distinction between automatic
        injection and an explicit search, but now accepts a semantic match as
        evidence too — that is the whole point of this phase. A memory still
        has to be *about* the query in some measurable way; it just no longer
        has to share vocabulary to qualify.
        """
        candidates = await self._candidates(category)
        if not candidates:
            self.last_stats = RetrievalStats(mode="hybrid", merged_candidates=0)
            return []

        vectors, query_vector, fell_back = await self._semantic(query, candidates)
        semantic_available = query_vector is not None and bool(vectors)

        info = (
            self._embeddings.provider.info
            if self._embeddings is not None and semantic_available
            else None
        )
        now = datetime.now(timezone.utc)

        scored: list[ScoredMemory] = []
        semantic_hits = 0
        lexical_hits = 0

        for memory in candidates:
            lexical = _lexical_signal(memory, query, category=category)
            if lexical > 0.0:
                lexical_hits += 1

            semantic = 0.0
            vector = vectors.get(memory.id) if semantic_available else None
            if vector is not None and query_vector is not None and info is not None:
                semantic = info.rescale(cosine_similarity(query_vector, vector))
                if semantic > 0.0:
                    semantic_hits += 1

            exact = exact_term_overlap(query, memory.content)
            score = fuse_score(
                memory,
                semantic=semantic,
                lexical=lexical,
                category=category,
                exact=exact,
                now=now,
                semantic_available=semantic_available,
            )
            scored.append(
                ScoredMemory(
                    memory=memory,
                    score=round(score, 4),
                    text_score=round(max(lexical, semantic), 4),
                    semantic_score=round(semantic, 4),
                    lexical_score=round(lexical, 4),
                    matched_exact=exact,
                )
            )

        relevant = [
            item
            for item in scored
            if item.score >= self._min_relevance
            and (not require_text_match or item.text_score >= MIN_INJECTION_SIGNAL)
        ]
        relevant.sort(key=lambda item: item.score, reverse=True)
        result = relevant[:limit]

        self.last_stats = RetrievalStats(
            mode="hybrid" if semantic_available else "lexical",
            semantic_candidates=semantic_hits,
            lexical_candidates=lexical_hits,
            merged_candidates=len(candidates),
            returned=len(result),
            fell_back=fell_back,
        )
        return result

    async def _candidates(self, category: MemoryCategory | None) -> list[Memory]:
        """The pool to rank.

        Every active memory, not a keyword prefilter. A prefilter would defeat
        semantic retrieval outright: the memories worth finding are exactly
        the ones sharing no words with the query. At personal scale the whole
        active set is a few hundred rows and scoring it costs milliseconds.
        """
        return await self._repository.list(
            category=category,
            status=MemoryStatus.active,
            limit=self._candidate_pool,
        )

    async def _semantic(
        self, query: str, candidates: list[Memory]
    ) -> tuple[dict[uuid.UUID, list[float]], list[float] | None, bool]:
        """Query vector and stored memory vectors, or empty on any failure."""
        if self._embeddings is None or not self._embeddings.available:
            return {}, None, self._embeddings is not None and self._embeddings.enabled

        query_vector = await self._embeddings.embed_query(query)
        if query_vector is None:
            self._embeddings.diagnostics.retrieval_fallbacks += 1
            logger.debug("No query embedding available; using lexical retrieval only")
            return {}, None, True

        vectors = await self._embeddings.load_vectors(
            self._session, [memory.id for memory in candidates]
        )
        # Memories without a vector are still ranked, on their lexical signal
        # alone. Excluding them would make a partial backfill worse than no
        # backfill at all.
        return vectors, query_vector, False


def token_overlap_ratio(query: str, content: str) -> float:
    """Share of the query's content words that appear in the memory.

    Used by the evaluation harness to describe why a result ranked where it
    did; not part of scoring.
    """
    query_tokens = content_tokens(query)
    if not query_tokens:
        return 0.0
    return len(query_tokens & content_tokens(content)) / len(query_tokens)
