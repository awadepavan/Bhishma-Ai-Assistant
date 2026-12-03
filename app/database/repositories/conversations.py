"""Data access for conversations. No LLM calls happen anywhere in this module."""

from __future__ import annotations

import logging
import uuid

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.base import utcnow
from app.database.models import DEFAULT_USER_ID, Conversation, Message
from app.exceptions import ConversationNotFoundError

logger = logging.getLogger(__name__)


class ConversationRepository:
    """All conversation queries. Services depend on this, never on SQLAlchemy."""

    def __init__(
        self, session: AsyncSession, *, user_id: uuid.UUID = DEFAULT_USER_ID
    ) -> None:
        self._session = session
        self._user_id = user_id

    async def create(self, *, title: str | None = None) -> Conversation:
        conversation = Conversation(title=title, user_id=self._user_id)
        self._session.add(conversation)
        await self._session.flush()  # populate defaults without ending the transaction
        logger.info("Conversation created id=%s", conversation.id)
        return conversation

    async def get(self, conversation_id: uuid.UUID) -> Conversation | None:
        conversation = await self._session.get(Conversation, conversation_id)
        if conversation is not None and conversation.user_id != self._user_id:
            # Another user's conversation is reported as absent, so the API
            # cannot be used to probe which ids exist.
            return None
        return conversation

    async def get_or_raise(self, conversation_id: uuid.UUID) -> Conversation:
        conversation = await self.get(conversation_id)
        if conversation is None:
            raise ConversationNotFoundError()
        return conversation

    async def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        include_archived: bool = False,
    ) -> list[Conversation]:
        """Most recently updated first — the order a sidebar wants."""
        statement = sa.select(Conversation).where(Conversation.user_id == self._user_id)
        if not include_archived:
            statement = statement.where(Conversation.archived.is_(False))
        statement = (
            statement.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)
        )
        result = await self._session.scalars(statement)
        return list(result)

    async def count(self, *, include_archived: bool = False) -> int:
        """Total conversations for this user, for pagination metadata."""
        statement = sa.select(sa.func.count()).select_from(Conversation).where(
            Conversation.user_id == self._user_id
        )
        if not include_archived:
            statement = statement.where(Conversation.archived.is_(False))
        return int(await self._session.scalar(statement) or 0)

    async def count_messages(self, conversation_id: uuid.UUID) -> int:
        statement = sa.select(sa.func.count()).select_from(Message).where(
            Message.conversation_id == conversation_id
        )
        return int(await self._session.scalar(statement) or 0)

    async def set_title(self, conversation_id: uuid.UUID, title: str) -> Conversation:
        conversation = await self.get_or_raise(conversation_id)
        conversation.title = title
        conversation.updated_at = utcnow()
        await self._session.flush()
        return conversation

    async def touch(self, conversation_id: uuid.UUID) -> None:
        """Bump updated_at so the conversation floats to the top of the list."""
        await self._session.execute(
            sa.update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=utcnow())
        )

    async def set_archived(self, conversation_id: uuid.UUID, archived: bool) -> Conversation:
        conversation = await self.get_or_raise(conversation_id)
        conversation.archived = archived
        conversation.updated_at = utcnow()
        await self._session.flush()
        return conversation

    async def delete(self, conversation_id: uuid.UUID) -> bool:
        """Hard delete. Messages go with it via ON DELETE CASCADE."""
        conversation = await self.get(conversation_id)
        if conversation is None:
            return False
        await self._session.delete(conversation)
        await self._session.flush()
        logger.info("Conversation deleted id=%s", conversation_id)
        return True
