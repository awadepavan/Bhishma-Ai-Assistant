"""ChatService: the full turn, with a fake model. Zero Gemini requests."""

from __future__ import annotations

import os
import uuid

import pytest

from app.agents.bhishma import build_bhishma_agent
from app.database.database import session_scope
from app.database.repositories import MessageRepository
from app.exceptions import ConversationNotFoundError, EmptyMessageError
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from app.sessions.database_session import DatabaseSession
from tests.fakes import RecordingModel


def _service(factory, model: RecordingModel) -> ChatService:
    return ChatService(
        conversations=ConversationService(factory),
        session_factory=factory,
        agent=build_bhishma_agent(model=model),
    )


class TestTurnPersistence:
    async def test_a_turn_stores_both_the_question_and_the_answer(self, factory):
        model = RecordingModel(["Decorators wrap functions."])
        service = _service(factory, model)
        conversation_id = await service.start()

        turn = await service.send(conversation_id, "Explain decorators")

        assert turn.reply == "Decorators wrap functions."
        async with session_scope(factory) as db:
            stored = await MessageRepository(db).list_items(conversation_id)
        assert [m.role for m in stored] == ["user", "assistant"]
        assert stored[0].content == "Explain decorators"
        assert stored[1].content == "Decorators wrap functions."

    async def test_history_is_not_duplicated(self, factory):
        """The SDK writes to the session; the service must not write as well."""
        service = _service(factory, RecordingModel(["ok"]))
        conversation_id = await service.start()

        await service.send(conversation_id, "hello")

        async with session_scope(factory) as db:
            count = await MessageRepository(db).count(conversation_id)
        assert count == 2  # exactly one user item and one assistant item

    async def test_the_first_message_titles_the_conversation(self, factory):
        service = _service(factory, RecordingModel(["ok"]))
        conversation_id = await service.start()

        turn = await service.send(conversation_id, "Explain Python decorators please")

        assert turn.title == "Explain Python decorators please"
        assert (await ConversationService(factory).get(conversation_id)).title == turn.title

    async def test_later_messages_do_not_retitle(self, factory):
        service = _service(factory, RecordingModel(["ok"]))
        conversation_id = await service.start()
        await service.send(conversation_id, "First topic")

        second = await service.send(conversation_id, "Completely different topic")

        assert second.title is None


class TestContextContinuity:
    async def test_earlier_turns_are_replayed_to_the_model(self, factory):
        model = RecordingModel(["noted", "pineapple"])
        service = _service(factory, model)
        conversation_id = await service.start()

        await service.send(conversation_id, "My test word is pineapple.")
        await service.send(conversation_id, "What was my test word?")

        # The second call must have carried the first exchange with it.
        assert "pineapple" in model.received_text(1)
        assert len(model.calls[1]) > len(model.calls[0])

    async def test_context_survives_a_brand_new_session_object(self, factory):
        """Phase 3's actual promise, at service level.

        The second turn runs through a completely fresh ChatService and a fresh
        DatabaseSession — nothing is carried in memory between them.
        """
        first_model = RecordingModel(["Noted."])
        conversation_id = await _service(factory, first_model).start()
        await _service(factory, first_model).send(
            conversation_id, "My test word is pineapple."
        )

        second_model = RecordingModel(["pineapple"])
        turn = await _service(factory, second_model).send(
            conversation_id, "What was my test word?"
        )

        assert "pineapple" in second_model.received_text(0)
        assert turn.reply == "pineapple"

    async def test_conversations_stay_isolated_at_service_level(self, factory):
        service_model = RecordingModel(["ok"])
        service = _service(factory, service_model)
        first = await service.start()
        second = await service.start()

        await service.send(first, "secret is pineapple")
        await service.send(second, "unrelated question")

        assert "pineapple" not in service_model.received_text(-1)


class TestValidation:
    async def test_empty_messages_are_rejected_before_any_model_call(self, factory):
        model = RecordingModel(["ok"])
        service = _service(factory, model)
        conversation_id = await service.start()

        with pytest.raises(EmptyMessageError):
            await service.send(conversation_id, "   ")

        assert model.calls == []

    async def test_oversized_messages_are_rejected(self, factory):
        from app.exceptions import BhishmaError

        model = RecordingModel(["ok"])
        service = _service(factory, model)
        conversation_id = await service.start()

        with pytest.raises(BhishmaError):
            await service.send(conversation_id, "x" * 40_000)
        assert model.calls == []

    async def test_a_deleted_conversation_cannot_be_resumed(self, factory):
        model = RecordingModel(["ok"])
        service = _service(factory, model)
        conversation_id = await service.start()
        await ConversationService(factory).delete(conversation_id)

        with pytest.raises(ConversationNotFoundError):
            await service.send(conversation_id, "still there?")

        # No quota is spent discovering the conversation is gone.
        assert model.calls == []

    async def test_an_unknown_conversation_cannot_be_resumed(self, factory):
        service = _service(factory, RecordingModel(["ok"]))
        with pytest.raises(ConversationNotFoundError):
            await service.send(uuid.uuid4(), "hello")


class TestNoQuotaForDatabaseWork:
    """Section 20: conversation management must never call the provider."""

    async def test_create_list_rename_delete_make_no_model_calls(self, factory):
        model = RecordingModel(["ok"])
        service = _service(factory, model)

        conversation_id = await service.start()
        conversations = ConversationService(factory)
        await conversations.list()
        await conversations.rename(conversation_id, "Renamed locally")
        await conversations.get(conversation_id)
        await conversations.transcript(conversation_id)
        await conversations.archive(conversation_id)
        await conversations.delete(conversation_id)

        assert model.calls == []


@pytest.mark.live
class TestLiveGemini:
    """Opt-in only: RUN_LIVE_TESTS=1 pytest -m live

    Consumes real Gemini quota, so it is skipped by default.
    """

    @pytest.mark.skipif(
        os.getenv("RUN_LIVE_TESTS") != "1", reason="live tests disabled"
    )
    async def test_real_model_recalls_context_across_sessions(self, factory):
        conversations = ConversationService(factory)
        summary = await conversations.create()

        first = ChatService(conversations=conversations, session_factory=factory)
        await first.send(summary.id, "My test word is pineapple. Just acknowledge it.")

        # A brand-new service, agent and session object.
        second = ChatService(conversations=conversations, session_factory=factory)
        turn = await second.send(
            summary.id, "What was my test word? Reply with the single word only."
        )

        assert "pineapple" in turn.reply.lower()
        assert await DatabaseSession(summary.id, session_factory=factory).get_items()
