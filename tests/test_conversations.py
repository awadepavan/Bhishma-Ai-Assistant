"""Conversation and message persistence. No provider calls anywhere."""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa

from app.database.base import utcnow
from app.database.database import session_scope
from app.database.models import Message
from app.database.repositories import MessageRepository, NewMessage
from app.exceptions import ConversationNotFoundError, InvalidConversationIdError
from app.services.conversation_service import ConversationService
from app.services.titles import derive_title
from tests.conftest import assistant_item, user_item


def _msg(text: str, role: str = "user") -> NewMessage:
    return NewMessage(raw_item=user_item(text), role=role, content=text)


class TestConversationLifecycle:
    async def test_create_starts_untitled(self, factory):
        summary = await ConversationService(factory).create()
        assert isinstance(summary.id, uuid.UUID)
        assert summary.message_count == 0
        assert summary.archived is False

    async def test_get_unknown_conversation_raises_friendly_error(self, factory):
        with pytest.raises(ConversationNotFoundError):
            await ConversationService(factory).get(uuid.uuid4())

    async def test_malformed_id_is_rejected_before_touching_the_database(self, factory):
        with pytest.raises(InvalidConversationIdError):
            await ConversationService(factory).get("not-a-uuid")

    async def test_list_orders_by_most_recently_updated(self, factory):
        service = ConversationService(factory)
        first = await service.create()
        second = await service.create()
        await service.rename(first.id, "Touched last")

        listed = await service.list()
        assert [c.id for c in listed][:2] == [first.id, second.id]

    async def test_archived_conversations_are_hidden_by_default(self, factory):
        service = ConversationService(factory)
        summary = await service.create()
        await service.archive(summary.id)

        assert summary.id not in [c.id for c in await service.list()]
        assert summary.id in [c.id for c in await service.list(include_archived=True)]

    async def test_rename_persists(self, factory):
        service = ConversationService(factory)
        summary = await service.create()
        await service.rename(summary.id, "Bhishma architecture")
        assert (await service.get(summary.id)).title == "Bhishma architecture"


class TestCascadeDeletion:
    async def test_deleting_a_conversation_deletes_its_messages(self, factory):
        service = ConversationService(factory)
        summary = await service.create()

        async with session_scope(factory) as session:
            await MessageRepository(session).add_many(summary.id, [_msg("hello")])

        assert await service.delete(summary.id) is True

        async with session_scope(factory) as session:
            # Orphaned rows here would mean the SQLite foreign_keys pragma is off.
            assert await MessageRepository(session).count(summary.id) == 0

    async def test_deleting_a_missing_conversation_reports_false(self, factory):
        assert await ConversationService(factory).delete(uuid.uuid4()) is False


class TestMessageOrdering:
    async def test_sequence_numbers_are_consecutive_from_one(self, factory, conversation_id):
        async with session_scope(factory) as session:
            rows = await MessageRepository(session).add_many(
                conversation_id, [_msg("one"), _msg("two")]
            )
        assert [row.sequence_number for row in rows] == [1, 2]

    async def test_ordering_survives_identical_timestamps(self, factory, conversation_id):
        """Timestamps can tie; sequence numbers cannot."""
        async with session_scope(factory) as session:
            await MessageRepository(session).add_many(
                conversation_id, [_msg(str(n)) for n in range(5)]
            )

        frozen = utcnow()
        async with session_scope(factory) as session:
            await session.execute(
                sa.update(Message)
                .where(Message.conversation_id == conversation_id)
                .values(created_at=frozen)
            )

        async with session_scope(factory) as session:
            stored = await MessageRepository(session).list_items(conversation_id)
        assert [m.content for m in stored] == ["0", "1", "2", "3", "4"]

    async def test_limit_returns_the_latest_items_in_chronological_order(
        self, factory, conversation_id
    ):
        async with session_scope(factory) as session:
            await MessageRepository(session).add_many(
                conversation_id, [_msg(str(n)) for n in range(6)]
            )
        async with session_scope(factory) as session:
            latest = await MessageRepository(session).list_items(conversation_id, limit=2)
        assert [m.content for m in latest] == ["4", "5"]

    async def test_appending_continues_the_existing_sequence(self, factory, conversation_id):
        async with session_scope(factory) as session:
            await MessageRepository(session).add_many(conversation_id, [_msg("a")])
        async with session_scope(factory) as session:
            rows = await MessageRepository(session).add_many(
                conversation_id,
                [NewMessage(raw_item=assistant_item("b"), role="assistant", content="b")],
            )
        assert rows[0].sequence_number == 2

    async def test_pop_removes_only_the_last_message(self, factory, conversation_id):
        async with session_scope(factory) as session:
            await MessageRepository(session).add_many(
                conversation_id, [_msg("first"), _msg("last")]
            )
        async with session_scope(factory) as session:
            popped = await MessageRepository(session).pop_last(conversation_id)
        assert popped.content == "last"

        async with session_scope(factory) as session:
            remaining = await MessageRepository(session).list_items(conversation_id)
        assert [m.content for m in remaining] == ["first"]


class TestConversationIsolation:
    async def test_messages_do_not_leak_between_conversations(self, factory):
        service = ConversationService(factory)
        first = await service.create()
        second = await service.create()

        async with session_scope(factory) as session:
            repo = MessageRepository(session)
            await repo.add_many(first.id, [_msg("secret A")])
            await repo.add_many(second.id, [_msg("secret B")])

        async with session_scope(factory) as session:
            repo = MessageRepository(session)
            assert [m.content for m in await repo.list_items(first.id)] == ["secret A"]
            assert [m.content for m in await repo.list_items(second.id)] == ["secret B"]


class TestTitles:
    """Titles are derived locally; none of these cost a Gemini request."""

    @pytest.mark.parametrize(
        "message,expected",
        [
            ("Explain Python decorators", "Explain Python decorators"),
            ("  hello   there  ", "there"),
            ("", "New conversation"),
            ("Can you explain how asyncio event loops work?", "explain how asyncio event loops work?"),
        ],
    )
    def test_derives_readable_titles(self, message, expected):
        assert derive_title(message) == expected

    def test_long_titles_truncate_on_a_word_boundary(self):
        title = derive_title("Explain " + "supercalifragilistic " * 10)
        assert len(title) <= 53
        assert title.endswith("…")
        # The ellipsis must follow a complete word, never a chopped one.
        assert title.rstrip("…").split()[-1] == "supercalifragilistic"

    def test_first_line_only_for_pasted_blocks(self):
        assert derive_title("Fix this bug\n\ndef f():\n    pass") == "Fix this bug"

    async def test_title_is_set_once_and_never_overwritten(self, factory, conversation_id):
        service = ConversationService(factory)
        assert await service.ensure_title(conversation_id, "I am learning Pydantic") is not None
        assert await service.ensure_title(conversation_id, "Something else entirely") is None
        assert (await service.get(conversation_id)).title == "I am learning Pydantic"
