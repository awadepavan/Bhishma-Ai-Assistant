"""Data access for messages, including deterministic sequence allocation."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Message

logger = logging.getLogger(__name__)

# How many times to retry sequence allocation if a concurrent writer wins the race.
_SEQUENCE_RETRIES = 3


@dataclass(slots=True)
class NewMessage:
    """A message about to be stored.

    `raw_item` is the canonical SDK item; the other fields are projections of it
    computed by the sessions layer (which owns SDK-shape knowledge).
    """

    raw_item: dict[str, Any]
    role: str | None = None
    content: str | None = None
    item_type: str = "message"


class MessageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _next_sequence(self, conversation_id: uuid.UUID) -> int:
        statement = sa.select(sa.func.coalesce(sa.func.max(Message.sequence_number), 0)).where(
            Message.conversation_id == conversation_id
        )
        return int(await self._session.scalar(statement) or 0) + 1

    async def add_many(
        self, conversation_id: uuid.UUID, messages: list[NewMessage]
    ) -> list[Message]:
        """Append messages, assigning consecutive sequence numbers.

        Ordering deliberately does not rely on timestamps: two messages written
        in the same millisecond would tie, and the SDK's history order must be
        exact. `sequence_number` is allocated as MAX+1 inside this transaction
        and protected by UNIQUE(conversation_id, sequence_number), so a
        concurrent writer causes a retry rather than a silently reordered
        history.
        """
        if not messages:
            return []

        for attempt in range(_SEQUENCE_RETRIES):
            start = await self._next_sequence(conversation_id)
            rows = [
                Message(
                    conversation_id=conversation_id,
                    sequence_number=start + offset,
                    role=message.role,
                    content=message.content,
                    item_type=message.item_type,
                    raw_item=message.raw_item,
                )
                for offset, message in enumerate(messages)
            ]
            self._session.add_all(rows)
            try:
                await self._session.flush()
                return rows
            except IntegrityError:
                await self._session.rollback()
                if attempt == _SEQUENCE_RETRIES - 1:
                    raise
                logger.warning(
                    "Sequence collision on conversation=%s, retrying (%d/%d)",
                    conversation_id,
                    attempt + 1,
                    _SEQUENCE_RETRIES,
                )
        return []  # pragma: no cover - unreachable, loop either returns or raises

    async def list_items(
        self,
        conversation_id: uuid.UUID,
        *,
        limit: int | None = None,
        after_sequence: int = 0,
    ) -> list[Message]:
        """Messages in chronological order.

        With `limit`, returns the *latest* N still in chronological order, which
        is what the SDK's Session protocol specifies.

        `after_sequence` skips messages a conversation summary already
        represents. They are still stored and still readable; they are simply
        not loaded into a turn that is going to be given the summary instead,
        since sending both pays twice for the same material.
        """
        base = sa.select(Message).where(Message.conversation_id == conversation_id)
        if after_sequence > 0:
            base = base.where(Message.sequence_number > after_sequence)

        if limit is None:
            return list(
                await self._session.scalars(base.order_by(Message.sequence_number.asc()))
            )

        if limit <= 0:
            return []

        newest_first = list(
            await self._session.scalars(
                base.order_by(Message.sequence_number.desc()).limit(limit)
            )
        )
        return list(reversed(newest_first))

    async def get_last(self, conversation_id: uuid.UUID) -> Message | None:
        statement = (
            sa.select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.sequence_number.desc())
            .limit(1)
        )
        return await self._session.scalar(statement)

    async def pop_last(self, conversation_id: uuid.UUID) -> Message | None:
        """Remove and return the most recent item (SDK `pop_item`)."""
        message = await self.get_last(conversation_id)
        if message is None:
            return None
        await self._session.delete(message)
        await self._session.flush()
        return message

    async def delete_all(self, conversation_id: uuid.UUID) -> int:
        result = await self._session.execute(
            sa.delete(Message).where(Message.conversation_id == conversation_id)
        )
        await self._session.flush()
        return int(result.rowcount or 0)

    async def count(self, conversation_id: uuid.UUID) -> int:
        statement = sa.select(sa.func.count()).select_from(Message).where(
            Message.conversation_id == conversation_id
        )
        return int(await self._session.scalar(statement) or 0)
