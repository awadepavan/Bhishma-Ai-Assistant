"""DatabaseSession: conformance to the SDK protocol, and real persistence."""

from __future__ import annotations

import uuid

import pytest
from agents.memory.session import Session
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.database.database import create_engine, init_database, session_scope
from app.database.repositories import MessageRepository
from app.exceptions import InvalidConversationIdError
from app.services.conversation_service import ConversationService
from app.sessions.database_session import DatabaseSession
from app.sessions.items import classify, extract_text, project
from app.sessions.windowing import FullHistory, RecentTurnsWindow
from tests.conftest import (
    assistant_item,
    function_call_item,
    function_output_item,
    user_item,
)


def _sqlite_url(path) -> str:
    return f"sqlite+aiosqlite:///{path.as_posix()}"


class TestProtocolConformance:
    def test_satisfies_the_sdk_session_protocol(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        # Session is @runtime_checkable, so this is the SDK's own check.
        assert isinstance(session, Session)

    def test_session_id_is_the_conversation_uuid(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        assert session.session_id == str(conversation_id)

    def test_accepts_a_string_conversation_id(self, conversation_id, factory):
        session = DatabaseSession(str(conversation_id), session_factory=factory)
        assert session.conversation_id == conversation_id

    def test_rejects_a_malformed_conversation_id(self, factory):
        with pytest.raises(InvalidConversationIdError):
            DatabaseSession("obviously-not-a-uuid", session_factory=factory)


class TestSessionOperations:
    async def test_add_then_get_round_trips_items_losslessly(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        items = [user_item("Explain decorators"), assistant_item("A decorator is...")]

        await session.add_items(items)

        assert await session.get_items() == items

    async def test_get_items_on_an_empty_session_returns_empty(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        assert await session.get_items() == []

    async def test_add_items_with_an_empty_list_is_a_no_op(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([])
        assert await session.get_items() == []

    async def test_limit_returns_the_latest_items(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([user_item(str(n)) for n in range(5)])

        assert await session.get_items(limit=2) == [user_item("3"), user_item("4")]

    async def test_pop_item_removes_the_most_recent(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([user_item("first"), user_item("second")])

        assert await session.pop_item() == user_item("second")
        assert await session.get_items() == [user_item("first")]

    async def test_pop_item_on_empty_session_returns_none(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        assert await session.pop_item() is None

    async def test_clear_session_empties_history_but_keeps_the_conversation(
        self, conversation_id, factory
    ):
        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([user_item("hello")])

        await session.clear_session()

        assert await session.get_items() == []
        # The conversation itself must survive; only its messages are gone.
        assert (await ConversationService(factory).get(conversation_id)).message_count == 0

    async def test_adding_items_bumps_the_conversation_timestamp(self, factory):
        service = ConversationService(factory)
        summary = await service.create()
        before = summary.updated_at

        await DatabaseSession(summary.id, session_factory=factory).add_items(
            [user_item("hello")]
        )

        assert (await service.get(summary.id)).updated_at >= before


class TestToolItems:
    """Tool items have no `role`. Storing them must not corrupt history."""

    async def test_function_call_items_round_trip(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        items = [
            user_item("what do you remember?"),
            function_call_item("search_memory", "call_1", '{"query": "projects"}'),
            function_output_item("call_1", "Found 1 memory."),
            assistant_item("You are building Bhishma."),
        ]

        await session.add_items(items)

        assert await session.get_items() == items

    async def test_role_is_null_for_tool_items(self, conversation_id, factory):
        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([function_call_item("search_memory", "call_1")])

        async with session_scope(factory) as db:
            stored = await MessageRepository(db).list_items(conversation_id)
        assert stored[0].role is None
        assert stored[0].item_type == "function_call"

    def test_projection_extracts_text_from_each_item_shape(self):
        assert extract_text(user_item("plain string")) == "plain string"
        assert extract_text(assistant_item("nested part")) == "nested part"
        assert extract_text(function_output_item("c1", "tool result")) == "tool result"
        assert extract_text(function_call_item("f", "c1")) is None

    def test_classification_handles_items_without_a_type_key(self):
        assert classify(user_item("hi")) == "message"
        assert classify(function_call_item("f", "c1")) == "function_call"
        assert classify({"something": "unrecognised"}) == "other"

    def test_unknown_roles_are_stored_as_null_rather_than_violating_the_check(self):
        projected = project({"role": "moderator", "content": "hi"})
        assert projected.role is None
        # The original item is still preserved verbatim.
        assert projected.raw_item["role"] == "moderator"


class TestSessionIsolation:
    async def test_two_conversations_never_see_each_other(self, factory):
        service = ConversationService(factory)
        first = await service.create()
        second = await service.create()

        await DatabaseSession(first.id, session_factory=factory).add_items(
            [user_item("my test word is pineapple")]
        )
        await DatabaseSession(second.id, session_factory=factory).add_items(
            [user_item("completely unrelated")]
        )

        assert await DatabaseSession(first.id, session_factory=factory).get_items() == [
            user_item("my test word is pineapple")
        ]
        assert await DatabaseSession(second.id, session_factory=factory).get_items() == [
            user_item("completely unrelated")
        ]

    async def test_clearing_one_session_leaves_the_other_intact(self, factory):
        service = ConversationService(factory)
        first = await service.create()
        second = await service.create()
        await DatabaseSession(first.id, session_factory=factory).add_items([user_item("a")])
        await DatabaseSession(second.id, session_factory=factory).add_items([user_item("b")])

        await DatabaseSession(first.id, session_factory=factory).clear_session()

        assert await DatabaseSession(second.id, session_factory=factory).get_items() == [
            user_item("b")
        ]


class TestPersistenceAcrossProcesses:
    """The core Phase 3 guarantee.

    These tests dispose the engine entirely between the two halves, so the
    second half genuinely re-opens the database file rather than reusing a warm
    SQLAlchemy session or identity map.
    """

    async def test_history_survives_a_full_engine_restart(self, db_path):
        url = _sqlite_url(db_path)

        # --- "Process A" ----------------------------------------------------
        engine_a = create_engine(url=url)
        await init_database(engine_a)
        factory_a = async_sessionmaker(bind=engine_a, expire_on_commit=False)
        summary = await ConversationService(factory_a).create()
        await DatabaseSession(summary.id, session_factory=factory_a).add_items(
            [user_item("I am currently learning Pydantic"), assistant_item("Noted.")]
        )
        await engine_a.dispose()
        del engine_a, factory_a

        # --- "Process B": nothing in memory is reused ------------------------
        engine_b = create_engine(url=url)
        factory_b = async_sessionmaker(bind=engine_b, expire_on_commit=False)
        try:
            items = await DatabaseSession(summary.id, session_factory=factory_b).get_items()
            assert items[0] == user_item("I am currently learning Pydantic")
            assert len(items) == 2

            reopened = await ConversationService(factory_b).get(summary.id)
            assert reopened.message_count == 2
        finally:
            await engine_b.dispose()

    async def test_conversation_list_survives_a_restart(self, db_path):
        url = _sqlite_url(db_path)

        engine_a = create_engine(url=url)
        await init_database(engine_a)
        factory_a = async_sessionmaker(bind=engine_a, expire_on_commit=False)
        service_a = ConversationService(factory_a)
        summary = await service_a.create()
        await service_a.rename(summary.id, "Python decorators")
        await engine_a.dispose()

        engine_b = create_engine(url=url)
        factory_b = async_sessionmaker(bind=engine_b, expire_on_commit=False)
        try:
            listed = await ConversationService(factory_b).list()
            assert [c.title for c in listed] == ["Python decorators"]
        finally:
            await engine_b.dispose()

    async def test_appending_after_a_restart_continues_the_sequence(self, db_path):
        url = _sqlite_url(db_path)

        engine_a = create_engine(url=url)
        await init_database(engine_a)
        factory_a = async_sessionmaker(bind=engine_a, expire_on_commit=False)
        summary = await ConversationService(factory_a).create()
        await DatabaseSession(summary.id, session_factory=factory_a).add_items(
            [user_item("turn one")]
        )
        await engine_a.dispose()

        engine_b = create_engine(url=url)
        factory_b = async_sessionmaker(bind=engine_b, expire_on_commit=False)
        try:
            session = DatabaseSession(summary.id, session_factory=factory_b)
            await session.add_items([user_item("turn two")])
            async with session_scope(factory_b) as db:
                stored = await MessageRepository(db).list_items(summary.id)
            assert [m.sequence_number for m in stored] == [1, 2]
            assert [m.content for m in stored] == ["turn one", "turn two"]
        finally:
            await engine_b.dispose()


class TestWindowing:
    """The Phase 8 plug point behaves correctly today."""

    def test_full_history_returns_everything(self):
        items = [user_item(str(n)) for n in range(10)]
        assert FullHistory().select(items) == items

    def test_recent_window_keeps_only_the_latest(self):
        items = [user_item(str(n)) for n in range(10)]
        assert RecentTurnsWindow(3).select(items) == items[-3:]

    def test_recent_window_is_a_no_op_when_history_is_short(self):
        items = [user_item("a")]
        assert RecentTurnsWindow(5).select(items) == items

    def test_orphaned_tool_calls_are_re_attached(self):
        """A function_call_output without its function_call is malformed history
        and providers reject it, so trimming must rescue the call."""
        items = [
            user_item("old"),
            function_call_item("search_memory", "call_1"),
            function_output_item("call_1", "result"),
            assistant_item("answer"),
        ]

        selected = RecentTurnsWindow(2).select(items)

        call_ids = {i.get("call_id") for i in selected if i.get("type") == "function_call"}
        assert "call_1" in call_ids
        assert selected[-2:] == items[-2:]

    def test_invalid_window_size_is_rejected(self):
        with pytest.raises(ValueError):
            RecentTurnsWindow(0)

    async def test_session_applies_the_window_to_unlimited_reads(
        self, conversation_id, factory
    ):
        session = DatabaseSession(
            conversation_id, session_factory=factory, window=RecentTurnsWindow(2)
        )
        await session.add_items([user_item(str(n)) for n in range(5)])

        assert await session.get_items() == [user_item("3"), user_item("4")]


class TestCorruptedData:
    async def test_unreadable_rows_are_skipped_not_fatal(self, conversation_id, factory):
        """A row whose JSON is not an object cannot be replayed; the rest of the
        conversation must still load."""
        import sqlalchemy as sa

        from app.database.models import Message

        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([user_item("good one"), user_item("good two")])

        async with session_scope(factory) as db:
            await db.execute(
                sa.update(Message)
                .where(Message.sequence_number == 2)
                .values(raw_item=["not", "an", "object"])
            )

        items = await session.get_items()
        assert items == [user_item("good one")]

    async def test_session_for_a_deleted_conversation_reads_as_empty(self, factory):
        service = ConversationService(factory)
        summary = await service.create()
        await DatabaseSession(summary.id, session_factory=factory).add_items(
            [user_item("hello")]
        )
        await service.delete(summary.id)

        assert await DatabaseSession(summary.id, session_factory=factory).get_items() == []

    async def test_session_for_a_never_existing_conversation_reads_as_empty(self, factory):
        session = DatabaseSession(uuid.uuid4(), session_factory=factory)
        assert await session.get_items() == []
