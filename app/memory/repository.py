"""Data access for memories and the user profile.

Pure SQL concerns. No LLM calls, no business rules about what should be
remembered — those live in the service layer.
"""

from __future__ import annotations

import logging
import uuid

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.base import utcnow
from app.database.models import DEFAULT_USER_ID, Memory, UserProfile
from app.memory.normalization import normalize
from app.memory.schemas import MemoryCategory, MemorySource, MemoryStatus

logger = logging.getLogger(__name__)


class MemoryRepository:
    def __init__(self, session: AsyncSession, *, user_id: uuid.UUID = DEFAULT_USER_ID) -> None:
        self._session = session
        self._user_id = user_id

    def _owned(self, statement):
        """Every query is scoped to a user, so multi-user is not a rewrite."""
        return statement.where(Memory.user_id == self._user_id)

    async def create(
        self,
        *,
        content: str,
        category: MemoryCategory,
        source: MemorySource,
        importance: float,
        confidence: float,
        source_conversation_id: uuid.UUID | None = None,
        source_message_id: uuid.UUID | None = None,
        supersedes_memory_id: uuid.UUID | None = None,
    ) -> Memory:
        memory = Memory(
            user_id=self._user_id,
            content=content.strip(),
            normalized_content=normalize(content),
            category=category.value,
            source=source.value,
            status=MemoryStatus.active.value,
            importance=importance,
            confidence=confidence,
            source_conversation_id=source_conversation_id,
            source_message_id=source_message_id,
            supersedes_memory_id=supersedes_memory_id,
        )
        self._session.add(memory)
        await self._session.flush()
        logger.info("Memory created id=%s category=%s", memory.id, memory.category)
        return memory

    async def get(self, memory_id: uuid.UUID) -> Memory | None:
        memory = await self._session.get(Memory, memory_id)
        if memory is not None and memory.user_id != self._user_id:
            return None  # never leak another user's memory
        return memory

    async def list(
        self,
        *,
        category: MemoryCategory | None = None,
        status: MemoryStatus | None = MemoryStatus.active,
        statuses: list[MemoryStatus] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        """Active memories by default; outdated facts stay out of sight.

        `statuses` selects several at once, for the management UI's history
        views. Normal retrieval never passes it: mixing superseded facts into
        an answer about the present is exactly the failure this separation
        exists to prevent.
        """
        statement = self._owned(sa.select(Memory))
        if statuses:
            statement = statement.where(
                Memory.status.in_([item.value for item in statuses])
            )
        elif status is not None:
            statement = statement.where(Memory.status == status.value)
        if category is not None:
            statement = statement.where(Memory.category == category.value)
        statement = (
            statement.order_by(Memory.importance.desc(), Memory.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(await self._session.scalars(statement))

    async def find_by_normalized(
        self, normalized_content: str, category: MemoryCategory
    ) -> Memory | None:
        """Exact duplicate lookup: free, and catches most repeats."""
        statement = self._owned(
            sa.select(Memory).where(
                Memory.normalized_content == normalized_content,
                Memory.category == category.value,
                Memory.status == MemoryStatus.active.value,
            )
        )
        return await self._session.scalar(statement.limit(1))

    async def candidates_for_dedup(self, category: MemoryCategory) -> list[Memory]:
        """Active memories in the same category, for similarity comparison.

        Scoped by category because a preference never duplicates a career fact,
        which keeps the comparison set small enough to scan in Python.
        """
        statement = self._owned(
            sa.select(Memory).where(
                Memory.category == category.value,
                Memory.status == MemoryStatus.active.value,
            )
        )
        return list(await self._session.scalars(statement))

    async def search(
        self,
        tokens: list[str],
        *,
        category: MemoryCategory | None = None,
        limit: int = 50,
    ) -> list[Memory]:
        """Keyword prefilter over normalized text.

        Ranking happens in Python (see retrieval.py); SQL only narrows the set.
        With no tokens this returns the most important active memories, which
        is the right answer for "what do you know about me?".
        """
        statement = self._owned(
            sa.select(Memory).where(Memory.status == MemoryStatus.active.value)
        )
        if category is not None:
            statement = statement.where(Memory.category == category.value)
        if tokens:
            statement = statement.where(
                sa.or_(*[Memory.normalized_content.contains(token) for token in tokens])
            )
        statement = statement.order_by(Memory.importance.desc()).limit(limit)
        return list(await self._session.scalars(statement))

    async def update_content(
        self,
        memory_id: uuid.UUID,
        *,
        content: str | None = None,
        category: MemoryCategory | None = None,
        importance: float | None = None,
        confidence: float | None = None,
    ) -> Memory | None:
        memory = await self.get(memory_id)
        if memory is None:
            return None
        if content is not None:
            memory.content = content.strip()
            memory.normalized_content = normalize(content)
        if category is not None:
            memory.category = category.value
        if importance is not None:
            memory.importance = importance
        if confidence is not None:
            memory.confidence = confidence
        memory.updated_at = utcnow()
        await self._session.flush()
        return memory

    async def set_status(self, memory_id: uuid.UUID, status: MemoryStatus) -> Memory | None:
        memory = await self.get(memory_id)
        if memory is None:
            return None
        memory.status = status.value
        memory.updated_at = utcnow()
        await self._session.flush()
        logger.info("Memory %s -> %s", memory_id, status.value)
        return memory

    async def touch(self, memory_ids: list[uuid.UUID]) -> None:
        """Record that memories were actually used, feeding the recency signal.

        Usage only. This says Bhishma read the memory, not that it is still
        true, so it deliberately leaves `last_confirmed_at` alone.
        """
        if not memory_ids:
            return
        await self._session.execute(
            sa.update(Memory)
            .where(Memory.id.in_(memory_ids), Memory.user_id == self._user_id)
            .values(last_accessed_at=utcnow(), access_count=Memory.access_count + 1)
        )

    async def confirm(self, memory_id: uuid.UUID) -> None:
        """Record that the *user* reaffirmed this fact.

        Only ever called when the user restated something Bhishma already
        knew. Keeping this separate from `touch` is what stops a stale fact
        looking fresh forever simply because it kept being injected into
        prompts.
        """
        await self._session.execute(
            sa.update(Memory)
            .where(Memory.id == memory_id, Memory.user_id == self._user_id)
            .values(last_confirmed_at=utcnow())
        )

    async def delete(self, memory_id: uuid.UUID) -> bool:
        """Hard delete, for when the user wants a fact genuinely gone."""
        memory = await self.get(memory_id)
        if memory is None:
            return False
        await self._session.delete(memory)
        await self._session.flush()
        logger.info("Memory hard-deleted id=%s", memory_id)
        return True

    async def delete_all(self) -> int:
        result = await self._session.execute(
            sa.delete(Memory).where(Memory.user_id == self._user_id)
        )
        await self._session.flush()
        return int(result.rowcount or 0)

    async def count(
        self,
        *,
        status: MemoryStatus | None = MemoryStatus.active,
        statuses: list[MemoryStatus] | None = None,
    ) -> int:
        statement = self._owned(sa.select(sa.func.count()).select_from(Memory))
        if statuses:
            statement = statement.where(
                Memory.status.in_([item.value for item in statuses])
            )
        elif status is not None:
            statement = statement.where(Memory.status == status.value)
        return int(await self._session.scalar(statement) or 0)

    async def count_by_status(self) -> dict[str, int]:
        """Row counts per status, for the memory health report."""
        rows = await self._session.execute(
            self._owned(
                sa.select(Memory.status, sa.func.count()).select_from(Memory)
            ).group_by(Memory.status)
        )
        return {status: int(count) for status, count in rows}

    async def link_consolidated(
        self, duplicate_id: uuid.UUID, canonical_id: uuid.UUID
    ) -> None:
        """Record that one memory was folded into another."""
        await self._session.execute(
            sa.update(Memory)
            .where(Memory.id == duplicate_id, Memory.user_id == self._user_id)
            .values(consolidated_into_memory_id=canonical_id)
        )

    async def superseded_by(self, memory_id: uuid.UUID) -> Memory | None:
        """The memory that replaced this one, if any.

        `supersedes_memory_id` points backwards, from new to old, so finding
        the replacement means looking for whoever names this memory.
        """
        statement = self._owned(
            sa.select(Memory).where(Memory.supersedes_memory_id == memory_id)
        )
        return await self._session.scalar(statement.order_by(Memory.created_at.desc()).limit(1))


class ProfileRepository:
    def __init__(self, session: AsyncSession, *, user_id: uuid.UUID = DEFAULT_USER_ID) -> None:
        self._session = session
        self._user_id = user_id

    async def get_or_create(self) -> UserProfile:
        profile = await self._session.get(UserProfile, self._user_id)
        if profile is None:
            profile = UserProfile(user_id=self._user_id)
            self._session.add(profile)
            await self._session.flush()
        return profile

    async def update(self, **fields: str | None) -> UserProfile:
        """Set named fields. Passing None clears a field deliberately."""
        profile = await self.get_or_create()
        allowed = {"display_name", "occupation", "location"}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unknown profile field: {key}")
            setattr(profile, key, value.strip() if isinstance(value, str) else value)
        profile.updated_at = utcnow()
        await self._session.flush()
        return profile

    async def clear(self) -> UserProfile:
        return await self.update(display_name=None, occupation=None, location=None)
