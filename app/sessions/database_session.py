"""`DatabaseSession` — the Agents SDK Session backed by our own tables.

This is what makes our database the single source of truth. The SDK never
keeps its own copy of the conversation: it asks this object for history and
hands this object new items, and both operations go straight to `messages`.

Interface verified against openai-agents 0.22.0 `agents.memory.session.Session`
(a runtime-checkable Protocol):

    session_id: str
    session_settings: SessionSettings | None
    async get_items(limit: int | None = None) -> list[TResponseInputItem]
    async add_items(items: list[TResponseInputItem]) -> None
    async pop_item() -> TResponseInputItem | None
    async clear_session() -> None
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from agents.memory.session_settings import SessionSettings, resolve_session_limit
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database.database import get_session_factory, session_scope
from app.database.repositories import ConversationRepository, MessageRepository
from app.sessions.items import project_all
from app.sessions.windowing import FullHistory, HistoryWindow

logger = logging.getLogger(__name__)


class DatabaseSession:
    """Conversation history for one conversation, stored in SQLite/PostgreSQL.

    Each method opens its own short transaction rather than holding one open
    for the session's lifetime. A chat turn can take many seconds waiting on
    the model, and holding a write transaction across that would block every
    other reader on SQLite.
    """

    def __init__(
        self,
        conversation_id: uuid.UUID | str,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        window: HistoryWindow | None = None,
        session_settings: SessionSettings | dict[str, Any] | None = None,
        after_sequence: int = 0,
    ) -> None:
        self.conversation_id = _coerce_uuid(conversation_id)
        # The SDK identifies sessions by string; ours is the conversation UUID.
        self.session_id = str(self.conversation_id)
        self.session_settings = session_settings
        self._factory = session_factory
        self._window = window or FullHistory()
        # Everything at or below this sequence is already represented by the
        # conversation summary and is not loaded into the turn. Zero means
        # "no summary", which is how every conversation starts and how the
        # whole system behaved before summaries existed.
        self._after_sequence = after_sequence
        # Set on every get_items so the caller can report how much history was
        # actually sent to the model versus how much is stored.
        self.last_items_total = 0
        self.last_items_selected = 0
        self.last_items_stored = 0

    # -- SDK protocol -------------------------------------------------------

    async def get_items(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return history in chronological order, newest-N when limited."""
        effective_limit = resolve_session_limit(limit, self.session_settings)
        async with session_scope(self._factory) as session:
            repository = MessageRepository(session)
            messages = await repository.list_items(
                self.conversation_id,
                limit=effective_limit,
                after_sequence=self._after_sequence,
            )
            # Reported separately from `last_items_total` so diagnostics can
            # say "20 of 184 messages", where 184 is what is actually stored
            # rather than only what this turn chose to look at.
            self.last_items_stored = (
                await repository.count(self.conversation_id)
                if self._after_sequence
                else len(messages)
            )
        items = [message.raw_item for message in messages if isinstance(message.raw_item, dict)]

        if len(items) != len(messages):
            # A row whose JSON is not a dict cannot be replayed; skip it rather
            # than crash the whole conversation.
            logger.warning(
                "Skipped %d unreadable item(s) in conversation %s",
                len(messages) - len(items),
                self.conversation_id,
            )

        selected = self._window.select(items) if effective_limit is None else items
        self.last_items_total = len(items)
        self.last_items_selected = len(selected)
        return selected

    async def add_items(self, items: list[Any]) -> None:
        """Persist new items and mark the conversation as recently active."""
        if not items:
            return
        async with session_scope(self._factory) as session:
            await MessageRepository(session).add_many(self.conversation_id, project_all(items))
            await ConversationRepository(session).touch(self.conversation_id)
        logger.debug("Stored %d item(s) in conversation %s", len(items), self.conversation_id)

    async def pop_item(self) -> dict[str, Any] | None:
        """Remove the most recent item. Used by the SDK to undo a turn."""
        async with session_scope(self._factory) as session:
            message = await MessageRepository(session).pop_last(self.conversation_id)
            return message.raw_item if message is not None else None

    async def clear_session(self) -> None:
        """Delete this conversation's history, keeping the conversation itself."""
        async with session_scope(self._factory) as session:
            removed = await MessageRepository(session).delete_all(self.conversation_id)
        logger.info("Cleared %d message(s) from conversation %s", removed, self.conversation_id)


def _coerce_uuid(value: uuid.UUID | str) -> uuid.UUID:
    from app.exceptions import InvalidConversationIdError

    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError) as exc:
        raise InvalidConversationIdError() from exc


async def build_session(
    conversation_id: uuid.UUID | str,
    *,
    window: HistoryWindow | None = None,
) -> DatabaseSession:
    """Convenience factory using the application's shared session factory."""
    return DatabaseSession(
        conversation_id, session_factory=get_session_factory(), window=window
    )
