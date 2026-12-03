"""Data access for conversation summaries and conversation-local facts.

Every query in this module is filtered by `conversation_id`, without
exception. That is the mechanism behind the isolation guarantee: a summary or
fact belonging to conversation A has no query path that could return it while
serving conversation B, because there is no method that does not take a
conversation to scope by.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.schemas import SUMMARY_SCHEMA_VERSION, ConversationSummaryData
from app.database.models import ConversationFact, ConversationSummary, Message
from app.memory.normalization import normalize

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SummaryView:
    """A summary detached from its session, safe to use after it closes."""

    conversation_id: uuid.UUID
    data: ConversationSummaryData
    covered_through_sequence: int
    source_message_count: int
    revision: int
    schema_version: int

    @property
    def is_current_schema(self) -> bool:
        return self.schema_version == SUMMARY_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class FactView:
    id: uuid.UUID
    content: str
    kind: str
    importance: float
    pinned: bool
    first_seen_sequence: int


@dataclass(frozen=True, slots=True)
class NewFact:
    content: str
    kind: str = "other"
    importance: float = 0.5
    pinned: bool = False
    first_seen_sequence: int = 0


class ConversationSummaryRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, conversation_id: uuid.UUID) -> SummaryView | None:
        row = await self._row(conversation_id)
        return _view(row) if row is not None else None

    async def _row(self, conversation_id: uuid.UUID) -> ConversationSummary | None:
        return await self._session.scalar(
            sa.select(ConversationSummary).where(
                ConversationSummary.conversation_id == conversation_id
            )
        )

    async def upsert(
        self,
        conversation_id: uuid.UUID,
        data: ConversationSummaryData,
        *,
        covered_through_sequence: int,
        source_message_count: int,
    ) -> SummaryView:
        """Write the validated summary and its coverage marker together.

        The two must move as one. A coverage marker written ahead of the
        summary would mark messages as represented by a summary that does not
        describe them, and they would never be summarised again — the material
        would simply vanish from every future context. The caller runs this
        inside a transaction and commits once, so either both land or neither
        does.
        """
        row = await self._row(conversation_id)
        payload = data.model_dump(mode="json")

        if row is None:
            row = ConversationSummary(
                conversation_id=conversation_id,
                data=payload,
                overview=data.overview,
                current_goal=data.current_goal,
                covered_through_sequence=covered_through_sequence,
                source_message_count=source_message_count,
                schema_version=SUMMARY_SCHEMA_VERSION,
                revision=1,
            )
            self._session.add(row)
        else:
            row.data = payload
            row.overview = data.overview
            row.current_goal = data.current_goal
            row.covered_through_sequence = covered_through_sequence
            row.source_message_count = source_message_count
            row.schema_version = SUMMARY_SCHEMA_VERSION
            row.revision += 1

        await self._session.flush()
        return _view(row)

    async def invalidate_from(self, conversation_id: uuid.UUID, sequence: int) -> bool:
        """Pull the coverage marker back to before `sequence`.

        For a future phase in which stored messages can be edited or deleted:
        a summary that describes a message which no longer says what it said is
        stale, and the honest response is to un-cover that range so the next
        checkpoint regenerates it. Nothing calls this during normal chat today,
        which is exactly why it exists now rather than being retrofitted later
        under pressure.
        """
        row = await self._row(conversation_id)
        if row is None or row.covered_through_sequence < sequence:
            return False
        row.covered_through_sequence = max(0, sequence - 1)
        await self._session.flush()
        logger.info(
            "Invalidated summary coverage for conversation %s back to %d",
            conversation_id,
            row.covered_through_sequence,
        )
        return True

    async def delete(self, conversation_id: uuid.UUID) -> bool:
        result = await self._session.execute(
            sa.delete(ConversationSummary).where(
                ConversationSummary.conversation_id == conversation_id
            )
        )
        await self._session.flush()
        return bool(result.rowcount)


class ConversationFactRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list(self, conversation_id: uuid.UUID) -> list[FactView]:
        rows = await self._session.scalars(
            sa.select(ConversationFact)
            .where(ConversationFact.conversation_id == conversation_id)
            .order_by(
                ConversationFact.pinned.desc(),
                ConversationFact.importance.desc(),
                ConversationFact.first_seen_sequence.asc(),
            )
        )
        return [
            FactView(
                id=row.id,
                content=row.content,
                kind=row.kind,
                importance=row.importance,
                pinned=row.pinned,
                first_seen_sequence=row.first_seen_sequence,
            )
            for row in rows
        ]

    async def count(self, conversation_id: uuid.UUID) -> int:
        return int(
            await self._session.scalar(
                sa.select(sa.func.count())
                .select_from(ConversationFact)
                .where(ConversationFact.conversation_id == conversation_id)
            )
            or 0
        )

    async def record(
        self, conversation_id: uuid.UUID, facts: list[NewFact], *, limit: int
    ) -> int:
        """Store facts, merging repeats. Returns how many rows were added.

        Deduplication is on normalised text and deterministic, so a checkpoint
        that re-extracts a fact it already stored costs a timestamp update
        rather than a duplicate row. Without it, "the property ID is 35658"
        would accumulate one copy per checkpoint for as long as the
        conversation kept mentioning it.
        """
        if not facts:
            return 0

        existing = {
            row.normalized_content: row
            for row in await self._session.scalars(
                sa.select(ConversationFact).where(
                    ConversationFact.conversation_id == conversation_id
                )
            )
        }

        added = 0
        for fact in facts:
            content = fact.content.strip()
            if not content:
                continue
            key = normalize(content) or content.casefold()
            row = existing.get(key)
            if row is not None:
                # Seen again: it is more established, not more numerous.
                row.last_seen_sequence = max(
                    row.last_seen_sequence, fact.first_seen_sequence
                )
                row.importance = max(row.importance, fact.importance)
                row.pinned = row.pinned or fact.pinned
                continue

            row = ConversationFact(
                conversation_id=conversation_id,
                content=content,
                normalized_content=key,
                kind=fact.kind,
                importance=fact.importance,
                pinned=fact.pinned,
                first_seen_sequence=fact.first_seen_sequence,
                last_seen_sequence=fact.first_seen_sequence,
            )
            self._session.add(row)
            existing[key] = row
            added += 1

        await self._session.flush()
        await self._retire_excess(conversation_id, limit)
        return added

    async def _retire_excess(self, conversation_id: uuid.UUID, limit: int) -> int:
        """Keep the store bounded.

        A conversation that runs for months would otherwise accumulate facts
        without limit, and a fact list too long to inject is the same as no
        fact list at all. When the cap is passed, the least important
        unpinned, oldest-seen facts go first.
        """
        total = await self.count(conversation_id)
        if total <= limit:
            return 0

        doomed = await self._session.scalars(
            sa.select(ConversationFact)
            .where(ConversationFact.conversation_id == conversation_id)
            .order_by(
                ConversationFact.pinned.asc(),
                ConversationFact.importance.asc(),
                ConversationFact.last_seen_sequence.asc(),
            )
            .limit(total - limit)
        )
        removed = 0
        for row in doomed:
            if row.pinned:
                # Never evict a pinned fact: pinning is the explicit statement
                # that this one matters more than the cap.
                continue
            await self._session.delete(row)
            removed += 1
        await self._session.flush()
        if removed:
            logger.info("Retired %d conversation fact(s) over the cap", removed)
        return removed

    async def delete_all(self, conversation_id: uuid.UUID) -> int:
        result = await self._session.execute(
            sa.delete(ConversationFact).where(
                ConversationFact.conversation_id == conversation_id
            )
        )
        await self._session.flush()
        return int(result.rowcount or 0)


async def max_sequence(session: AsyncSession, conversation_id: uuid.UUID) -> int:
    """The highest stored sequence number in a conversation, or 0."""
    return int(
        await session.scalar(
            sa.select(sa.func.coalesce(sa.func.max(Message.sequence_number), 0)).where(
                Message.conversation_id == conversation_id
            )
        )
        or 0
    )


def _view(row: ConversationSummary) -> SummaryView:
    data = row.data if isinstance(row.data, dict) else {}
    try:
        parsed = ConversationSummaryData.model_validate(data)
    except Exception:  # noqa: BLE001 - a stored summary must never break a turn
        logger.warning(
            "Stored summary for conversation %s could not be read; treating as empty",
            row.conversation_id,
        )
        parsed = ConversationSummaryData()
    return SummaryView(
        conversation_id=row.conversation_id,
        data=parsed,
        covered_through_sequence=row.covered_through_sequence,
        source_message_count=row.source_message_count,
        revision=row.revision,
        schema_version=row.schema_version,
    )
