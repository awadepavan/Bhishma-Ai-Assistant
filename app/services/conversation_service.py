"""Conversation lifecycle. Contains no LLM calls of any kind.

Listing, opening, renaming, archiving and deleting conversations all run
entirely against the local database and consume zero provider quota.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database.database import session_scope
from app.database.models import DEFAULT_USER_ID
from app.database.repositories import ConversationRepository, MessageRepository
from app.exceptions import InvalidConversationIdError
from app.services.titles import derive_title

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MessageView:
    """One readable message, detached from the database session."""

    id: uuid.UUID
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    """Detached view of a conversation, safe to use after the session closes."""

    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime
    archived: bool
    message_count: int


class ConversationService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        user_id: uuid.UUID = DEFAULT_USER_ID,
    ) -> None:
        self._factory = session_factory
        self._user_id = user_id

    def _repo(self, session) -> ConversationRepository:
        return ConversationRepository(session, user_id=self._user_id)

    @staticmethod
    def parse_id(value: str | uuid.UUID) -> uuid.UUID:
        """Validate a user-supplied id before it reaches the database."""
        if isinstance(value, uuid.UUID):
            return value
        try:
            return uuid.UUID(str(value).strip())
        except (ValueError, AttributeError, TypeError) as exc:
            raise InvalidConversationIdError() from exc

    async def create(self, *, title: str | None = None) -> ConversationSummary:
        async with session_scope(self._factory) as session:
            conversation = await self._repo(session).create(title=title)
            return _summarise(conversation, 0)

    async def get(self, conversation_id: uuid.UUID | str) -> ConversationSummary:
        conversation_id = self.parse_id(conversation_id)
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            conversation = await repo.get_or_raise(conversation_id)
            count = await repo.count_messages(conversation_id)
            return _summarise(conversation, count)

    async def list(
        self, *, limit: int = 20, offset: int = 0, include_archived: bool = False
    ) -> list[ConversationSummary]:
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            conversations = await repo.list(
                limit=limit, offset=offset, include_archived=include_archived
            )
            summaries = []
            for conversation in conversations:
                count = await repo.count_messages(conversation.id)
                summaries.append(_summarise(conversation, count))
            return summaries

    async def rename(self, conversation_id: uuid.UUID | str, title: str) -> ConversationSummary:
        conversation_id = self.parse_id(conversation_id)
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            conversation = await repo.set_title(conversation_id, title.strip()[:200])
            count = await repo.count_messages(conversation_id)
            return _summarise(conversation, count)

    async def ensure_title(
        self, conversation_id: uuid.UUID, first_message: str
    ) -> str | None:
        """Give an untitled conversation a title derived from its first message.

        Returns the new title, or None if the conversation already had one.
        """
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            conversation = await repo.get_or_raise(conversation_id)
            if conversation.title:
                return None
            title = derive_title(first_message)
            await repo.set_title(conversation_id, title)
            logger.info("Titled conversation %s -> %r", conversation_id, title)
            return title

    async def archive(self, conversation_id: uuid.UUID | str) -> ConversationSummary:
        conversation_id = self.parse_id(conversation_id)
        async with session_scope(self._factory) as session:
            repo = self._repo(session)
            conversation = await repo.set_archived(conversation_id, True)
            count = await repo.count_messages(conversation_id)
            return _summarise(conversation, count)

    async def delete(self, conversation_id: uuid.UUID | str) -> bool:
        """Delete a conversation and, by cascade, all of its messages."""
        conversation_id = self.parse_id(conversation_id)
        async with session_scope(self._factory) as session:
            return await self._repo(session).delete(conversation_id)

    async def count(self, *, include_archived: bool = False) -> int:
        async with session_scope(self._factory) as session:
            return await self._repo(session).count(include_archived=include_archived)

    async def messages(
        self, conversation_id: uuid.UUID | str, *, limit: int = 200
    ) -> list[MessageView]:
        """Readable messages for the API, in order.

        Only user and assistant turns with text: tool-call plumbing is internal
        and has no place in a public conversation view.
        """
        conversation_id = self.parse_id(conversation_id)
        async with session_scope(self._factory) as session:
            await self._repo(session).get_or_raise(conversation_id)
            rows = await MessageRepository(session).list_items(conversation_id, limit=limit)
            return [
                MessageView(
                    id=row.id,
                    role=row.role or "assistant",
                    content=row.content or "",
                    created_at=row.created_at,
                )
                for row in rows
                if row.content and row.role in ("user", "assistant")
            ]

    async def last_assistant_message(
        self, conversation_id: uuid.UUID
    ) -> MessageView | None:
        """The assistant turn just written by a run, for the API to reference."""
        messages = await self.messages(conversation_id, limit=10)
        for message in reversed(messages):
            if message.role == "assistant":
                return message
        return None

    async def transcript(self, conversation_id: uuid.UUID | str, *, limit: int = 20):
        """Readable recent history, for showing context when resuming a chat."""
        conversation_id = self.parse_id(conversation_id)
        async with session_scope(self._factory) as session:
            await self._repo(session).get_or_raise(conversation_id)
            messages = await MessageRepository(session).list_items(conversation_id, limit=limit)
            return [
                (message.role or message.item_type, message.content)
                for message in messages
                if message.content and message.role in ("user", "assistant")
            ]


def _summarise(conversation, message_count: int) -> ConversationSummary:
    return ConversationSummary(
        id=conversation.id,
        title=conversation.title or "Untitled conversation",
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        archived=conversation.archived,
        message_count=message_count,
    )
