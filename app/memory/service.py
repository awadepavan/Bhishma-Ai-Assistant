"""Memory business rules: what to store, what to merge, what to replace.

Every decision here is deterministic and local. Storing an explicit
"remember that ..." costs **zero** Gemini requests: normalisation, similarity
and conflict resolution are all plain Python, because on a free tier turning
one user message into three model calls is not affordable.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database.database import session_scope
from app.database.models import DEFAULT_USER_ID
from app.memory.embeddings.service import EmbeddingService
from app.memory.embeddings.vectors import cosine_similarity
from app.memory.hybrid import HybridMemoryRetriever
from app.memory.matching import MatchOutcome, resolve_match
from app.memory.normalization import (
    containment,
    normalize,
    shares_grounding,
    similarity,
    suggests_addition,
    suggests_replacement,
)
from app.memory.repository import MemoryRepository, ProfileRepository
from app.memory.retrieval import KeywordRetriever, ScoredMemory, build_context_block
from app.memory.schemas import (
    CURRENT_STATE_CATEGORIES,
    MemoryAction,
    MemoryActionResult,
    MemoryCandidate,
    MemoryCategory,
    MemoryDecision,
    MemorySearchResponse,
    MemorySearchResult,
    MemorySource,
    MemoryStatus,
    MemoryView,
)
from app.memory.semantic import MergeVerdict, may_merge

logger = logging.getLogger(__name__)

# Similarity thresholds for deduplication. Tuned so obvious restatements merge
# while genuinely different facts in the same category stay separate.
DUPLICATE_THRESHOLD = 0.75      # "prefers Python" vs "prefers python."
CONTAINMENT_THRESHOLD = 0.85    # "prefers Python" inside "prefers Python for backend"
RELATED_THRESHOLD = 0.35        # close enough to be about the same subject

# Cosine above which two same-category statements are *proposed* as the same
# fact. Measured on the configured model: genuine paraphrases sit around 0.86
# while two different preferences sit around 0.77, so this sits between them.
#
# It is a proposal, never a decision. Contradictions score 0.87-0.88 — higher
# than real duplicates — so `may_merge` still has to rule on every pair this
# threshold admits. See app/memory/semantic.py.
SEMANTIC_DUPLICATE_THRESHOLD = 0.82

# Anything shorter than this is not a durable fact.
MIN_MEANINGFUL_TOKENS = 1


@dataclass(frozen=True, slots=True)
class RetrievedContext:
    """What the chat service injects into a run."""

    block: str
    memories: list[MemoryView]
    ids: list[uuid.UUID]

    @property
    def is_empty(self) -> bool:
        return not self.memories


class MemoryService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        user_id: uuid.UUID = DEFAULT_USER_ID,
        embeddings: EmbeddingService | None = None,
        retrieval_mode: str = "hybrid",
    ) -> None:
        self._factory = session_factory
        self._user_id = user_id
        # Optional throughout. Every path that uses it also works without it,
        # which is what makes "embeddings are unavailable" a degraded mode
        # rather than an outage.
        self._embeddings = embeddings
        self._retrieval_mode = (retrieval_mode or "hybrid").strip().lower()
        # Set by the last search, for diagnostics. Counts only.
        self.last_retrieval_stats = None

    @property
    def embeddings(self) -> EmbeddingService | None:
        return self._embeddings

    def _repo(self, session: AsyncSession) -> MemoryRepository:
        return MemoryRepository(session, user_id=self._user_id)

    # -- writing ------------------------------------------------------------

    async def remember(
        self,
        candidate: MemoryCandidate,
        *,
        grounding_message: str | None = None,
    ) -> MemoryDecision:
        """Store a fact, merging or replacing instead of duplicating.

        `grounding_message` is the user's own message. When present, an
        automatically extracted candidate must share vocabulary with it —
        the guard against Bhishma remembering its own suggestions as facts.

        The resulting memory is embedded after the write commits. Doing it here
        rather than at each call site is what stops a memory created through
        chat from silently never being embedded, which would leave semantic
        retrieval quietly working on stale data.
        """
        decision = await self._remember(candidate, grounding_message=grounding_message)
        if decision.memory_id is not None:
            await self.sync_embedding(decision.memory_id)
        return decision

    async def _remember(
        self,
        candidate: MemoryCandidate,
        *,
        grounding_message: str | None = None,
    ) -> MemoryDecision:
        """The write itself, in one transaction and with no network call."""
        content = candidate.content.strip()
        if len(normalize(content).split()) < MIN_MEANINGFUL_TOKENS or not content:
            return MemoryDecision(
                action=MemoryAction.ignore, reason="content too short to be a fact"
            )

        if _looks_like_tool_payload(content):
            return MemoryDecision(
                action=MemoryAction.ignore, reason="content looks like tool JSON"
            )

        if (
            candidate.source is MemorySource.automatic_extraction
            and grounding_message is not None
            and not shares_grounding(content, grounding_message)
        ):
            logger.info("Rejected ungrounded memory candidate: %r", content[:80])
            return MemoryDecision(
                action=MemoryAction.ignore,
                reason="not grounded in the user's own message",
            )

        async with session_scope(self._factory) as session:
            repo = self._repo(session)

            # An explicit replacement target skips all guesswork.
            if candidate.replaces_memory_id is not None:
                decision = await self._supersede(repo, candidate, candidate.replaces_memory_id)
                if decision is not None:
                    return decision

            # 1. Exact normalized match: free, and the most common repeat.
            exact = await repo.find_by_normalized(normalize(content), candidate.category)
            if exact is not None:
                await self._reinforce(repo, exact, candidate)
                return MemoryDecision(
                    action=MemoryAction.duplicate,
                    memory_id=exact.id,
                    similarity=1.0,
                    reason="identical after normalisation",
                )

            # 2. Near-duplicate or contradiction within the same category.
            existing = await repo.candidates_for_dedup(candidate.category)
            best, best_similarity, best_containment = _closest(content, existing)

            # "I am ALSO working on X" is the user explicitly telling us this is
            # an additional fact, so never merge it into an existing one.
            additive = suggests_addition(content)

            if best is not None and not additive:
                lexically_close = (
                    best_similarity >= DUPLICATE_THRESHOLD
                    or best_containment >= CONTAINMENT_THRESHOLD
                )
                # The safety rules apply to whichever stage proposed the pair.
                # Word overlap is no better than cosine at telling "Project A"
                # from "Project B": both score them as near-identical, because
                # the single word that differs is the whole difference.
                if lexically_close and not may_merge(best.content, content).is_merge:
                    lexically_close = False

                if lexically_close:
                    # Keep whichever statement is more detailed.
                    if len(content) > len(best.content) + 10:
                        await repo.update_content(best.id, content=content)
                        reason = "refined an existing memory"
                    else:
                        await self._reinforce(repo, best, candidate)
                        reason = "restates an existing memory"
                    return MemoryDecision(
                        action=MemoryAction.duplicate,
                        memory_id=best.id,
                        similarity=round(best_similarity, 3),
                        reason=reason,
                    )

            # 3. Semantic near-duplicate: catches paraphrases the word
            #    overlap above cannot see. Only ever *proposes* a pair; the
            #    deterministic rules decide, because contradictions score
            #    higher than genuine restatements.
            if not additive:
                twin = await self._semantic_twin(session, content, existing)
                if twin is not None:
                    verdict = may_merge(twin.content, content)
                    if verdict.verdict is MergeVerdict.merge:
                        if len(content) > len(twin.content) + 10:
                            await repo.update_content(twin.id, content=content)
                            reason = "refined an existing memory (semantic match)"
                        else:
                            await self._reinforce(repo, twin, candidate)
                            reason = "restates an existing memory (semantic match)"
                        return MemoryDecision(
                            action=MemoryAction.duplicate,
                            memory_id=twin.id,
                            reason=reason,
                        )
                    logger.info(
                        "Semantic twin rejected for %r: %s", content[:60], verdict.reason
                    )

            if self._is_replacement(candidate, content):
                target = self._replacement_target(existing, best, best_similarity)
                if target is not None:
                    decision = await self._supersede(repo, candidate, target.id)
                    if decision is not None:
                        return decision

            created = await repo.create(
                content=content,
                category=candidate.category,
                source=candidate.source,
                importance=candidate.resolved_importance(),
                confidence=candidate.resolved_confidence(),
                source_conversation_id=candidate.source_conversation_id,
                source_message_id=candidate.source_message_id,
            )
            return MemoryDecision(
                action=MemoryAction.add,
                memory_id=created.id,
                similarity=round(best_similarity, 3),
                reason="new fact",
            )

    async def _semantic_twin(self, session, content: str, existing: list):
        """The closest same-category memory by meaning, if it is close enough.

        Returns a *candidate* only. Whether the pair may actually be merged is
        `may_merge`'s decision, and it refuses far more often than the cosine
        score alone would suggest.
        """
        if self._embeddings is None or not self._embeddings.available or not existing:
            return None

        vectors = await self._embeddings.load_vectors(
            session, [memory.id for memory in existing]
        )
        if not vectors:
            return None

        query_vector = await self._embeddings.embed_query(content)
        if query_vector is None:
            return None

        best = None
        best_score = 0.0
        for memory in existing:
            vector = vectors.get(memory.id)
            if vector is None:
                continue
            score = cosine_similarity(query_vector, vector)
            if score > best_score:
                best, best_score = memory, score

        if best is None or best_score < SEMANTIC_DUPLICATE_THRESHOLD:
            return None
        return best

    async def sync_embedding(self, memory_id: uuid.UUID) -> bool:
        """Bring one memory's vector up to date. Never raises.

        Deliberately called *after* the write that changed the memory has
        committed, never inside that transaction. Holding a database
        transaction open across a network request would make every memory
        write as slow and as failure-prone as the embedding provider, for a
        vector that is an optimisation. The cost is a window where a memory
        exists without a current vector — which lexical retrieval covers, and
        which the backfill closes.
        """
        if self._embeddings is None or not self._embeddings.available:
            return False
        try:
            async with session_scope(self._factory) as session:
                memory = await self._repo(session).get(memory_id)
                if memory is None:
                    return False
                if await self._embeddings.is_current(session, memory):
                    return True
                content = memory.content

            vectors = await self._embeddings.embed_texts([content])
            if not vectors:
                return False

            async with session_scope(self._factory) as session:
                await self._embeddings.store_vector(
                    session, memory_id=memory_id, content=content, vector=vectors[0]
                )
            return True
        except Exception:  # noqa: BLE001 - an optimisation must not break a write
            logger.exception("Failed to store embedding for memory %s", memory_id)
            return False

    def _is_replacement(self, candidate: MemoryCandidate, content: str) -> bool:
        """Does this new fact replace an old one, or sit alongside it?

        "I'm working on Project B now instead" replaces the current project.
        "I'm also working on Project B" does not. Only categories describing a
        single current state are eligible at all: a new skill never invalidates
        an old skill, and a new interest never invalidates an old interest.

        Note this deliberately does *not* require the two statements to look
        similar. "User works as a web developer" and "User now works as an AI
        engineer" share almost no words, yet the second plainly replaces the
        first — which is exactly the case that matters.
        """
        if candidate.category not in CURRENT_STATE_CATEGORIES:
            return False
        if suggests_addition(content):
            return False
        return suggests_replacement(content)

    @staticmethod
    def _replacement_target(existing: list, best, best_similarity: float):
        """Which memory does this replace?

        The closest match when there is a plausible one; otherwise the most
        recently updated fact in the category, since that is the current state
        being superseded.
        """
        if best is not None and best_similarity >= RELATED_THRESHOLD:
            return best
        if not existing:
            return None
        return max(existing, key=lambda memory: memory.updated_at)

    async def _supersede(
        self, repo: MemoryRepository, candidate: MemoryCandidate, old_id: uuid.UUID
    ) -> MemoryDecision | None:
        """Retire the old fact and link the new one to it."""
        old = await repo.get(old_id)
        if old is None:
            return None
        await repo.set_status(old_id, MemoryStatus.superseded)
        created = await repo.create(
            content=candidate.content.strip(),
            category=candidate.category,
            source=candidate.source,
            importance=candidate.resolved_importance(),
            confidence=candidate.resolved_confidence(),
            source_conversation_id=candidate.source_conversation_id,
            source_message_id=candidate.source_message_id,
            supersedes_memory_id=old_id,
        )
        logger.info("Memory %s superseded by %s", old_id, created.id)
        return MemoryDecision(
            action=MemoryAction.update,
            memory_id=created.id,
            superseded_memory_id=old_id,
            reason="replaces outdated information",
        )

    async def _reinforce(self, repo: MemoryRepository, memory, candidate: MemoryCandidate) -> None:
        """Hearing a fact again strengthens it rather than duplicating it.

        This is the one place `last_confirmed_at` moves: the user has just
        restated the fact, which is genuine evidence it is still true. Merely
        retrieving a memory never counts, however often it happens.
        """
        confidence = max(memory.confidence, candidate.resolved_confidence())
        importance = max(memory.importance, candidate.resolved_importance())
        await repo.update_content(memory.id, confidence=confidence, importance=importance)
        await repo.touch([memory.id])
        await repo.confirm(memory.id)

    async def update(
        self,
        memory_id: uuid.UUID,
        *,
        content: str | None = None,
        category: MemoryCategory | None = None,
        importance: float | None = None,
    ) -> MemoryView | None:
        async with session_scope(self._factory) as session:
            memory = await self._repo(session).update_content(
                memory_id, content=content, category=category, importance=importance
            )
            view = _to_view(memory) if memory else None

        # Outside the transaction: an edited body makes the stored vector
        # stale, and re-embedding is a network call that must not be held
        # inside a database transaction.
        if view is not None and content is not None:
            await self.sync_embedding(memory_id)
        return view

    async def forget(self, memory_id: uuid.UUID, *, hard: bool = False) -> bool:
        """Soft delete by default so a mistaken 'forget' is recoverable."""
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            if hard:
                return await repo.delete(memory_id)
            return await repo.set_status(memory_id, MemoryStatus.inactive) is not None

    async def forget_matching(self, query: str, *, limit: int = 3) -> list[MemoryView]:
        """Deactivate memories matching a phrase. Costs no model call.

        Used by the `forget_memory` tool when the agent has a description
        rather than an id.
        """
        matches = await self.search(query, limit=limit)
        forgotten: list[MemoryView] = []
        for match in matches:
            if await self.forget(match.id):
                forgotten.append(match)
        return forgotten

    async def clear_all(self, *, include_profile: bool = True) -> int:
        """Erase everything Bhishma knows. Conversation history is untouched:
        history and memory are different things, and the user asked about
        memory."""
        async with session_scope(self._factory) as session:
            removed = await self._repo(session).delete_all()
            if include_profile:
                await ProfileRepository(session, user_id=self._user_id).clear()
        logger.info("Cleared %d memories", removed)
        return removed

    # -- reading ------------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: MemoryCategory | None = None,
        record_access: bool = False,
    ) -> list[MemoryView]:
        scored = await self._search_scored(
            query, limit=limit, category=category, record_access=record_access
        )
        return [item.to_view() for item in scored]

    async def _search_scored(
        self,
        query: str,
        *,
        limit: int,
        category: MemoryCategory | None = None,
        record_access: bool = False,
        require_text_match: bool = False,
    ) -> list[ScoredMemory]:
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            retriever = self._retriever(repo, session)
            results = await retriever.search(
                query, limit=limit, category=category, require_text_match=require_text_match
            )
            if record_access and results:
                # Records that a memory was *used*, which is not the same as
                # the user confirming it is still true. `last_confirmed_at`
                # is deliberately left alone here.
                await repo.touch([item.memory.id for item in results])
            self.last_retrieval_stats = getattr(retriever, "last_stats", None)
            return results

    def _retriever(self, repo: MemoryRepository, session: AsyncSession):
        """Whichever retriever configuration asks for.

        Hybrid handles its own degradation, so "the provider is down" does not
        need to reach this decision — only a deliberate choice to run lexical
        or semantic does.
        """
        if self._retrieval_mode == "lexical" or self._embeddings is None:
            return KeywordRetriever(repo)
        return HybridMemoryRetriever(repo, session=session, embeddings=self._embeddings)

    async def list(
        self,
        *,
        category: MemoryCategory | None = None,
        status: MemoryStatus | None = MemoryStatus.active,
        limit: int = 100,
    ) -> list[MemoryView]:
        async with session_scope(self._factory) as session:
            rows = await self._repo(session).list(
                category=category, status=status, limit=limit
            )
            return [_to_view(row) for row in rows]

    async def list_with_history(
        self,
        *,
        category: MemoryCategory | None = None,
        status: MemoryStatus | None = MemoryStatus.active,
        limit: int = 100,
    ) -> list[tuple[MemoryView, str | None, str | None]]:
        """Memories with the wording either side of a supersession.

        Returned as text rather than ids: a user looking at "Web Developer,
        superseded" wants to see "replaced by AI Engineer", not a UUID. The
        management view is the only caller — the agent never sees any of this.
        """
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            rows = await repo.list(category=category, status=status, limit=limit)

            results: list[tuple[MemoryView, str | None, str | None]] = []
            for row in rows:
                replaced_by = None
                replaces = None
                if row.status != MemoryStatus.active.value:
                    successor = await repo.superseded_by(row.id)
                    if successor is None and row.consolidated_into_memory_id:
                        successor = await repo.get(row.consolidated_into_memory_id)
                    replaced_by = successor.content if successor else None
                if row.supersedes_memory_id:
                    previous = await repo.get(row.supersedes_memory_id)
                    replaces = previous.content if previous else None
                results.append((_to_view(row), replaced_by, replaces))
            return results

    async def get(self, memory_id: uuid.UUID) -> MemoryView | None:
        async with session_scope(self._factory) as session:
            memory = await self._repo(session).get(memory_id)
            return _to_view(memory) if memory else None

    async def count(self, *, status: MemoryStatus | None = MemoryStatus.active) -> int:
        async with session_scope(self._factory) as session:
            return await self._repo(session).count(status=status)

    async def search_structured(
        self,
        query: str,
        *,
        limit: int = 5,
        category: MemoryCategory | None = None,
        record_access: bool = False,
    ) -> MemorySearchResponse:
        """Search, shaped for a tool result.

        Returns only what the model needs — id, category, content, score — and
        none of the internal bookkeeping.
        """
        scored = await self._search_scored(
            query, limit=limit, category=category, record_access=record_access
        )
        return MemorySearchResponse(
            matches=[
                MemorySearchResult(
                    memory_id=item.memory.id,
                    category=MemoryCategory(item.memory.category),
                    content=item.memory.content,
                    score=min(item.score, 1.0),
                )
                for item in scored
            ]
        )

    async def correct(
        self,
        memory_id: uuid.UUID,
        *,
        content: str,
        category: MemoryCategory | None = None,
    ) -> MemoryView | None:
        """Replace a memory with a corrected version, preserving the old one.

        Distinct from `update`, deliberately. When the *user corrects a fact*
        ("I'm an AI engineer now, not a web developer") the old statement is
        real history worth keeping, so it is superseded and linked. When the
        user simply edits the wording of a memory in the CLI, `update` mutates
        in place because there is no history worth preserving.

        Both halves happen in one transaction: the old memory is never retired
        without its replacement existing.
        """
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            existing = await repo.get(memory_id)
            if existing is None:
                return None

            target_category = category or MemoryCategory(existing.category)
            if normalize(existing.content) == normalize(content):
                return _to_view(existing)  # nothing actually changed

            await repo.set_status(memory_id, MemoryStatus.superseded)
            created = await repo.create(
                content=content,
                category=target_category,
                source=MemorySource.explicit_user,
                importance=existing.importance,
                confidence=existing.confidence,
                source_conversation_id=existing.source_conversation_id,
                supersedes_memory_id=memory_id,
            )
            logger.info("Memory %s corrected, superseded by %s", memory_id, created.id)
            corrected = _to_view(created)

        # The superseded memory keeps its old vector: it is history, and
        # retrieval excludes it anyway.
        await self.sync_embedding(corrected.id)
        return corrected

    async def forget_by_description(self, description: str) -> MemoryActionResult:
        """Forget a memory named in plain words, refusing to guess.

        Deleting the wrong memory is worse than asking, so an ambiguous match
        changes nothing and returns the candidates instead. This replaces the
        Phase 4 behaviour of always forgetting the top-scoring match.
        """
        if not description.strip():
            return MemoryActionResult(
                success=False, action="forget", message="Nothing specified to forget."
            )

        scored = await self._search_scored(description, limit=5)
        decision = resolve_match(scored)

        if decision.outcome is MatchOutcome.no_match:
            return MemoryActionResult(
                success=False,
                action="forget",
                message="That is not currently stored, so there is nothing to forget.",
            )

        if decision.outcome is MatchOutcome.ambiguous:
            return MemoryActionResult(
                success=False,
                action="forget",
                message="Several memories could match; ask which one.",
                needs_clarification=True,
                options=[
                    MemorySearchResult(
                        memory_id=item.memory.id,
                        category=MemoryCategory(item.memory.category),
                        content=item.memory.content,
                        score=min(item.score, 1.0),
                    )
                    for item in decision.candidates
                ],
            )

        target = decision.best.memory
        await self.forget(target.id)
        logger.info("Forgot memory %s by description", target.id)
        return MemoryActionResult(
            success=True, action="forget", memory_id=target.id, message="Forgotten."
        )

    async def build_context(self, message: str, *, limit: int = 5) -> RetrievedContext:
        """Relevant memories for one user message, ready for the prompt.

        Retrieval is a plain database query: injecting personal context costs
        no extra Gemini request.
        """
        # require_text_match: only inject memories this message actually
        # touches, so unrelated personal facts never leak into plain answers.
        scored = await self._search_scored(
            message, limit=limit, record_access=True, require_text_match=True
        )
        views = [item.to_view() for item in scored]
        return RetrievedContext(
            block=build_context_block(views),
            memories=views,
            ids=[item.memory.id for item in scored],
        )


def _closest(content: str, existing: list) -> tuple[object | None, float, float]:
    """Most similar existing memory, with both similarity measures."""
    best = None
    best_similarity = 0.0
    best_containment = 0.0
    for memory in existing:
        score = similarity(content, memory.content)
        overlap = containment(content, memory.content)
        if score > best_similarity or (score == best_similarity and overlap > best_containment):
            best, best_similarity, best_containment = memory, score, overlap
    return best, best_similarity, best_containment


def _looks_like_tool_payload(content: str) -> bool:
    """Tool-call JSON must never become a personal memory."""
    stripped = content.strip()
    if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
        return True
    return '":' in stripped and stripped.count('"') >= 4


def _to_view(memory) -> MemoryView:
    return MemoryView.model_validate(
        {
            "id": memory.id,
            "category": memory.category,
            "content": memory.content,
            "importance": memory.importance,
            "confidence": memory.confidence,
            "source": memory.source,
            "status": memory.status,
            "created_at": memory.created_at,
            "updated_at": memory.updated_at,
            "access_count": memory.access_count,
        }
    )


class ProfileService:
    """Structured identity. Kept deliberately small (name, occupation, location).

    A field earns a place here only if it is singular, slow-changing and
    useful on almost any request. Everything else is a memory.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        user_id: uuid.UUID = DEFAULT_USER_ID,
    ) -> None:
        self._factory = session_factory
        self._user_id = user_id

    async def get(self) -> dict[str, str | None]:
        async with session_scope(self._factory) as session:
            profile = await ProfileRepository(session, user_id=self._user_id).get_or_create()
            return {
                "display_name": profile.display_name,
                "occupation": profile.occupation,
                "location": profile.location,
            }

    ALLOWED_FIELDS = frozenset({"display_name", "occupation", "location"})

    async def update(self, **fields: str | None) -> dict[str, str | None]:
        # Validate before opening a transaction, so a caller mistake surfaces as
        # a ValueError rather than being wrapped as a database failure.
        unknown = set(fields) - self.ALLOWED_FIELDS
        if unknown:
            raise ValueError(f"Unknown profile field(s): {', '.join(sorted(unknown))}")
        async with session_scope(self._factory) as session:
            await ProfileRepository(session, user_id=self._user_id).update(**fields)
        return await self.get()

    async def clear(self) -> dict[str, str | None]:
        async with session_scope(self._factory) as session:
            await ProfileRepository(session, user_id=self._user_id).clear()
        return await self.get()

    async def summary_line(self) -> str:
        """One compact line for the prompt, omitting anything unknown."""
        profile = await self.get()
        parts = [f"{key.replace('_', ' ')}: {value}" for key, value in profile.items() if value]
        return "; ".join(parts)


def integrity_is_duplicate(error: IntegrityError) -> bool:
    """The unique index on active normalized content fired."""
    return "uq_memories_active_normalized" in str(error.orig)
