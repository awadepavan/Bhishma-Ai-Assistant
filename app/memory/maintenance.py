"""Memory maintenance: embedding backfill, health, and lifecycle candidates.

Deliberately separate from the chat path. A normal turn retrieves and answers;
it never scans the whole memory set, re-embeds, consolidates or archives.
Maintenance is something the user runs, not something that happens quietly
behind every message and turns one question into a hundred requests.

Nothing here deletes anything. Archival and consolidation move memories
between states and record what happened, so the result is always inspectable
and always reversible.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database.database import session_scope
from app.database.models import DEFAULT_USER_ID, Memory
from app.memory.embeddings.service import EmbeddingService
from app.memory.embeddings.vectors import cosine_similarity
from app.memory.repository import MemoryRepository
from app.memory.schemas import MemoryCategory, MemoryStatus
from app.memory.semantic import MergeVerdict, may_merge
from app.memory.service import SEMANTIC_DUPLICATE_THRESHOLD

logger = logging.getLogger(__name__)

# How long a memory in each category stays relevant without being reaffirmed.
#
# Categories age differently because facts age differently. A stated
# preference is close to permanent; the framework someone is studying this
# month is not. These are archival *candidacy* windows — nothing is archived
# automatically, and nothing is ever deleted.
CATEGORY_HALF_LIFE_DAYS: dict[str, float] = {
    # Stable identity and long-running facts.
    "personal": 3650.0,
    "preference": 3650.0,
    "relationship": 1825.0,
    "education": 1825.0,
    "technical_skill": 1095.0,
    "important_event": 1095.0,
    "interest": 730.0,
    "habit": 730.0,
    "goal": 545.0,
    "career": 545.0,
    "decision": 365.0,
    # Current-state categories, which genuinely turn over.
    "project": 270.0,
    "learning": 180.0,
    "custom": 365.0,
}
DEFAULT_HALF_LIFE_DAYS = 365.0

# Below this decayed relevance a memory becomes an archive *candidate*.
ARCHIVE_RELEVANCE_THRESHOLD = 0.25

# Importance above which a memory is never proposed for archival, however old.
# Something the user called important does not stop being important because
# they have not mentioned it for a year.
PROTECTED_IMPORTANCE = 0.8


def half_life_days(category: str) -> float:
    return CATEGORY_HALF_LIFE_DAYS.get(category, DEFAULT_HALF_LIFE_DAYS)


def relevance_decay(memory: Memory, *, now: datetime | None = None) -> float:
    """How relevant a memory still looks, from 1.0 down toward 0.

    Measured from the last point the memory was actually *reaffirmed* by the
    user, falling back to when it was written. Retrieval is not evidence: a
    fact that Bhishma injects into every prompt is not thereby confirmed, and
    counting that would make stale facts immortal.
    """
    now = now or datetime.now(timezone.utc)
    reference = memory.last_confirmed_at or memory.updated_at or memory.created_at
    if reference is None:
        return 1.0
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)

    age_days = max((now - reference).total_seconds() / 86_400.0, 0.0)
    return 0.5 ** (age_days / half_life_days(memory.category))


@dataclass(frozen=True, slots=True)
class MemoryHealth:
    """A deterministic picture of the memory store. No model request."""

    total: int
    by_status: dict[str, int]
    embedded: int
    embeddable: int
    stale_or_missing: int
    duplicate_candidates: int
    archive_candidates: int
    embedding_model: str

    @property
    def active(self) -> int:
        return self.by_status.get("active", 0)

    def render(self) -> str:
        lines = [
            f"Total memories: {self.total}",
            f"  Active:     {self.by_status.get('active', 0)}",
            f"  Superseded: {self.by_status.get('superseded', 0)}",
            f"  Archived:   {self.by_status.get('archived', 0)}",
            f"  Inactive:   {self.by_status.get('inactive', 0)}",
            f"Embedded: {self.embedded}/{self.embeddable} active ({self.embedding_model})",
        ]
        if self.stale_or_missing:
            lines.append(f"  Needing embedding: {self.stale_or_missing}")
        lines.append(f"Duplicate candidates: {self.duplicate_candidates}")
        lines.append(f"Archive candidates:   {self.archive_candidates}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class DuplicatePair:
    """Two active memories that appear to state the same fact."""

    keep: Memory
    duplicate: Memory
    similarity: float
    reason: str


@dataclass(frozen=True, slots=True)
class ArchiveCandidate:
    memory: Memory
    relevance: float
    age_days: float


@dataclass
class BackfillReport:
    processed: int = 0
    embedded: int = 0
    skipped: int = 0
    failed: int = 0
    batches: int = 0
    errors: list[str] = field(default_factory=list)

    def render(self) -> str:
        parts = [
            f"processed {self.processed}",
            f"embedded {self.embedded}",
            f"already current {self.skipped}",
        ]
        if self.failed:
            parts.append(f"failed {self.failed}")
        return ", ".join(parts) + f" ({self.batches} request batches)"


class MemoryMaintenanceService:
    """Everything that inspects or tidies the memory store as a whole."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        user_id: uuid.UUID = DEFAULT_USER_ID,
        embeddings: EmbeddingService | None = None,
        batch_size: int = 32,
    ) -> None:
        self._factory = session_factory
        self._user_id = user_id
        self._embeddings = embeddings
        self._batch_size = max(1, batch_size)

    def _repo(self, session: AsyncSession) -> MemoryRepository:
        return MemoryRepository(session, user_id=self._user_id)

    # -- embeddings ---------------------------------------------------------

    async def backfill_embeddings(
        self,
        *,
        include_inactive: bool = False,
        force: bool = False,
        limit: int | None = None,
        progress=None,
    ) -> BackfillReport:
        """Embed memories that need it.

        Resumable by construction: what needs embedding is derived from the
        stored content hash each run, so an interrupted backfill simply
        continues where the data says it left off. Nothing tracks progress
        separately, and nothing can get out of step with reality.
        """
        report = BackfillReport()
        if self._embeddings is None or not self._embeddings.enabled:
            report.errors.append("Semantic memory is disabled.")
            return report

        # `status=None` means "every status". Passing `statuses=None` would
        # instead fall through to the repository default of active-only, which
        # would make --all silently do nothing.
        status = None if include_inactive else MemoryStatus.active

        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            memories = await repo.list(status=status, limit=limit or 10_000)
            pending = (
                list(memories)
                if force
                else await self._embeddings.stale_or_missing(session, list(memories))
            )
            report.processed = len(memories)
            report.skipped = len(memories) - len(pending)
            # Detached from the session before any network call, so no
            # transaction is held open across a provider request.
            work = [(memory.id, memory.content) for memory in pending]

        for start in range(0, len(work), self._batch_size):
            chunk = work[start : start + self._batch_size]
            vectors = await self._embeddings.embed_texts([content for _, content in chunk])
            report.batches += 1

            if vectors is None:
                # Quota or provider failure. Stop rather than hammering it:
                # everything embedded so far is already committed, and the
                # next run resumes from there.
                report.failed += len(work) - start
                report.errors.append(
                    "Embedding provider unavailable; stopped early. "
                    "Re-run to continue from where this left off."
                )
                break

            async with session_scope(self._factory) as session:
                # strict: one vector per input is the provider contract, and a
                # mismatch would pair a memory with the wrong vector.
                for (memory_id, content), vector in zip(chunk, vectors, strict=True):
                    await self._embeddings.store_vector(
                        session, memory_id=memory_id, content=content, vector=vector
                    )
                    report.embedded += 1

            if progress is not None:
                progress(report.embedded, len(work))

        return report

    # -- health -------------------------------------------------------------

    async def health(self) -> MemoryHealth:
        """A full picture of the store. Entirely local: no model request."""
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            by_status = await repo.count_by_status()
            active = await repo.list(status=MemoryStatus.active, limit=10_000)

            stale = 0
            embedded = 0
            model = "disabled"
            if self._embeddings is not None and self._embeddings.enabled:
                model = self._embeddings.provider.info.model
                needing = await self._embeddings.stale_or_missing(session, list(active))
                stale = len(needing)
                embedded = len(active) - stale

            duplicates = await self._duplicate_pairs(session, list(active))
            archives = self._archive_candidates(list(active))

        return MemoryHealth(
            total=sum(by_status.values()),
            by_status=by_status,
            embedded=embedded,
            embeddable=len(active),
            stale_or_missing=stale,
            duplicate_candidates=len(duplicates),
            archive_candidates=len(archives),
            embedding_model=model,
        )

    # -- lifecycle ----------------------------------------------------------

    async def duplicate_candidates(self) -> list[DuplicatePair]:
        """Pairs of active memories that look like the same fact."""
        async with session_scope(self._factory) as session:
            active = await self._repo(session).list(status=MemoryStatus.active, limit=10_000)
            return await self._duplicate_pairs(session, list(active))

    async def _duplicate_pairs(
        self, session: AsyncSession, memories: list[Memory]
    ) -> list[DuplicatePair]:
        """Compare within each category, then apply the deterministic rules.

        Category scoping is doing real work here, not just saving comparisons:
        it is what keeps "is learning Python" and "prefers Python" from ever
        being proposed as duplicates, since they are different kinds of fact
        however close their vectors sit.
        """
        if self._embeddings is None or not self._embeddings.available or len(memories) < 2:
            return []

        vectors = await self._embeddings.load_vectors(
            session, [memory.id for memory in memories]
        )
        if not vectors:
            return []

        by_category: dict[str, list[Memory]] = {}
        for memory in memories:
            by_category.setdefault(memory.category, []).append(memory)

        pairs: list[DuplicatePair] = []
        for group in by_category.values():
            for index, first in enumerate(group):
                left = vectors.get(first.id)
                if left is None:
                    continue
                for second in group[index + 1 :]:
                    right = vectors.get(second.id)
                    if right is None:
                        continue
                    score = cosine_similarity(left, right)
                    if score < SEMANTIC_DUPLICATE_THRESHOLD:
                        continue
                    verdict = may_merge(first.content, second.content)
                    if verdict.verdict is not MergeVerdict.merge:
                        continue
                    # Keep the older memory: it carries the original
                    # provenance, and the newer one is the restatement.
                    keep, duplicate = (
                        (first, second)
                        if (first.created_at or datetime.min) <= (second.created_at or datetime.min)
                        else (second, first)
                    )
                    pairs.append(
                        DuplicatePair(
                            keep=keep,
                            duplicate=duplicate,
                            similarity=round(score, 4),
                            reason=verdict.reason,
                        )
                    )
        return pairs

    async def archive_candidates(self) -> list[ArchiveCandidate]:
        async with session_scope(self._factory) as session:
            active = await self._repo(session).list(status=MemoryStatus.active, limit=10_000)
            return self._archive_candidates(list(active))

    def _archive_candidates(self, memories: list[Memory]) -> list[ArchiveCandidate]:
        """Memories that have aged out of usefulness.

        A candidate is a suggestion, never an assertion that the fact is
        false. "Was learning FastAPI 18 months ago and has not mentioned it
        since" is a reason to stop injecting it into every prompt; it is not a
        reason to claim they stopped.
        """
        now = datetime.now(timezone.utc)
        candidates: list[ArchiveCandidate] = []

        for memory in memories:
            if memory.importance >= PROTECTED_IMPORTANCE:
                continue
            relevance = relevance_decay(memory, now=now)
            if relevance >= ARCHIVE_RELEVANCE_THRESHOLD:
                continue

            reference = memory.last_confirmed_at or memory.updated_at or memory.created_at
            if reference is not None and reference.tzinfo is None:
                reference = reference.replace(tzinfo=timezone.utc)
            age = (now - reference).total_seconds() / 86_400.0 if reference else 0.0

            candidates.append(
                ArchiveCandidate(
                    memory=memory, relevance=round(relevance, 4), age_days=round(age, 1)
                )
            )

        candidates.sort(key=lambda item: item.relevance)
        return candidates

    async def archive(self, memory_id: uuid.UUID) -> bool:
        """Move a memory out of retrieval while keeping it intact."""
        async with session_scope(self._factory) as session:
            updated = await self._repo(session).set_status(memory_id, MemoryStatus.archived)
            return updated is not None

    async def consolidate(
        self, keep_id: uuid.UUID, duplicate_ids: list[uuid.UUID]
    ) -> Memory | None:
        """Fold restatements into one canonical memory.

        The sources are superseded and linked to the survivor, not deleted:
        provenance — when each was learned, and from which conversation — is
        the only way to answer "why does Bhishma think this?" later, and a
        hard delete throws it away permanently.

        Conservative by design. It merges only pairs that the deterministic
        rules already accepted, and it never invents new wording, so no model
        request is involved.
        """
        if not duplicate_ids:
            return None

        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            keep = await repo.get(keep_id)
            if keep is None:
                return None

            for duplicate_id in duplicate_ids:
                if duplicate_id == keep_id:
                    continue
                duplicate = await repo.get(duplicate_id)
                if duplicate is None or duplicate.status != MemoryStatus.active.value:
                    continue
                # The survivor inherits the strongest confidence and
                # importance of the group: three statements of one fact are
                # better evidence than one.
                keep.confidence = max(keep.confidence, duplicate.confidence)
                keep.importance = max(keep.importance, duplicate.importance)
                duplicate.status = MemoryStatus.superseded.value
                duplicate.supersedes_memory_id = None
                # Points from the retired memory to the one that absorbed it,
                # which is what makes the consolidation inspectable.
                await repo.link_consolidated(duplicate.id, keep.id)

            await session.flush()
            logger.info(
                "Consolidated %d memories into %s", len(duplicate_ids), keep_id
            )
            return keep

    async def supersession_chain(self, memory_id: uuid.UUID) -> list[Memory]:
        """The history behind a memory, oldest first.

        Walks backwards through `supersedes_memory_id`, guarding against a
        cycle: a corrupted chain must not hang the process, and returning a
        partial history is far better than not returning.
        """
        chain: list[Memory] = []
        seen: set[uuid.UUID] = set()

        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            current = await repo.get(memory_id)
            while current is not None and current.id not in seen:
                seen.add(current.id)
                chain.append(current)
                if current.supersedes_memory_id is None:
                    break
                current = await repo.get(current.supersedes_memory_id)

        chain.reverse()
        return chain


def category_of(value: str) -> MemoryCategory | None:
    try:
        return MemoryCategory(value)
    except ValueError:
        return None
