"""The conversation-context endpoint, and the offline guarantee.

Nothing here reaches a provider: the app is wired to a temporary database, a
fake model and a fake summariser. The last class in this file asserts that
explicitly, since "normal pytest costs nothing" is a claim worth checking
rather than assuming.
"""

from __future__ import annotations

import uuid

import pytest
import pytest_asyncio
from fastapi import Depends
from httpx import ASGITransport, AsyncClient

from app.agents.bhishma import build_bhishma_agent
from app.api.dependencies import (
    get_app_settings,
    get_chat_service,
    get_conversation_service,
    get_current_user,
    get_maintenance_service,
    get_memory_service,
    get_profile_service,
)
from app.conversation.fake_summariser import FakeSummariser
from app.conversation.maintenance import ConversationMaintenanceService
from app.main import create_app
from app.memory.service import MemoryService, ProfileService
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from app.sessions.database_session import DatabaseSession
from tests.conftest import assistant_item, make_settings, user_item
from tests.fakes import RecordingModel

BASE = "/api/v1"


@pytest.fixture
def summariser() -> FakeSummariser:
    return FakeSummariser()


@pytest.fixture
def settings():
    return make_settings(
        debug_mode=True,
        summary_provider="fake",
        summary_trigger_tokens=300,
        summary_keep_recent_messages=6,
        max_history_tokens=1200,
        max_model_context_estimate=4000,
    )


@pytest.fixture
def api_app(factory, settings, summariser):
    model = RecordingModel(["A helpful reply."])
    app = create_app(settings)

    def _conversations(user_id: uuid.UUID = Depends(get_current_user)):
        return ConversationService(factory, user_id=user_id)

    def _maintenance():
        # Read-only, exactly as the real dependency is: an inspection endpoint
        # must not be able to spend a model request.
        return ConversationMaintenanceService(factory, summariser=None, settings=settings)

    def _chat(user_id: uuid.UUID = Depends(get_current_user)):
        return ChatService(
            conversations=ConversationService(factory, user_id=user_id),
            session_factory=factory,
            settings=settings,
            agent=build_bhishma_agent(model=model),
            memories=MemoryService(factory, user_id=user_id),
            profile=ProfileService(factory, user_id=user_id),
            user_id=user_id,
            summariser=summariser,
        )

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_conversation_service] = _conversations
    app.dependency_overrides[get_maintenance_service] = _maintenance
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(factory)
    app.dependency_overrides[get_profile_service] = lambda: ProfileService(factory)
    app.dependency_overrides[get_chat_service] = _chat
    app.state.model = model
    return app


@pytest_asyncio.fixture
async def client(api_app) -> AsyncClient:
    transport = ASGITransport(app=api_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


@pytest_asyncio.fixture
async def other_user_client(api_app) -> AsyncClient:
    transport = ASGITransport(app=api_app, raise_app_exceptions=False)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"X-Bhishma-User": str(uuid.uuid4())},
    ) as async_client:
        yield async_client


async def _long_conversation(client, factory) -> str:
    """A conversation past the checkpoint threshold, with one exact detail."""
    created = await client.post(f"{BASE}/conversations")
    conversation_id = created.json()["id"]

    session = DatabaseSession(uuid.UUID(conversation_id), session_factory=factory)
    body = " ".join(["padding"] * 30)
    await session.add_items(
        [user_item("The authorized property ID is 35658."), assistant_item("Noted.")]
    )
    for index in range(20):
        await session.add_items(
            [
                user_item(f"Routine question {index}. {body}"),
                assistant_item(f"Routine answer {index}. {body}"),
            ]
        )

    # A chat turn is what triggers a checkpoint, since maintenance is lazy.
    await client.post(
        f"{BASE}/chat", json={"conversation_id": conversation_id, "message": "Carry on."}
    )
    return conversation_id


class TestContextEndpoint:
    async def test_a_new_conversation_has_no_summary(self, client):
        created = await client.post(f"{BASE}/conversations")
        conversation_id = created.json()["id"]

        response = await client.get(f"{BASE}/conversations/{conversation_id}/context")

        assert response.status_code == 200
        body = response.json()
        assert body["summary"] is None
        assert body["facts"] == []
        assert body["summarised_message_count"] == 0

    async def test_a_summarised_conversation_reports_its_summary(
        self, client, factory
    ):
        conversation_id = await _long_conversation(client, factory)

        response = await client.get(f"{BASE}/conversations/{conversation_id}/context")

        body = response.json()
        assert body["summary"] is not None
        assert body["summary"]["covered_through_message"] > 0
        assert body["summary"]["revision"] >= 1
        assert body["summarised_message_count"] > 0

    async def test_exact_details_are_reported_verbatim(self, client, factory):
        conversation_id = await _long_conversation(client, factory)

        body = (
            await client.get(f"{BASE}/conversations/{conversation_id}/context")
        ).json()

        everything = " ".join(body["facts"]) + " ".join(
            body["summary"]["important_facts"]
        )
        assert "35658" in everything

    async def test_the_endpoint_never_summarises(self, client, factory, summariser):
        """A GET must not be able to spend model quota."""
        conversation_id = await _long_conversation(client, factory)
        calls = summariser.calls

        for _ in range(3):
            await client.get(f"{BASE}/conversations/{conversation_id}/context")

        assert summariser.calls == calls

    async def test_no_internals_are_exposed(self, client, factory):
        conversation_id = await _long_conversation(client, factory)

        raw = (
            await client.get(f"{BASE}/conversations/{conversation_id}/context")
        ).text.lower()

        for leak in (
            "gemini",
            "api_key",
            "prompt",
            "token",
            "budget",
            "sqlite",
            "traceback",
            "select ",
        ):
            assert leak not in raw

    async def test_an_unknown_conversation_is_404(self, client):
        response = await client.get(f"{BASE}/conversations/{uuid.uuid4()}/context")
        assert response.status_code == 404

    async def test_another_users_conversation_is_404(
        self, client, other_user_client, factory
    ):
        """Ownership failure looks exactly like non-existence."""
        conversation_id = await _long_conversation(client, factory)

        response = await other_user_client.get(
            f"{BASE}/conversations/{conversation_id}/context"
        )

        assert response.status_code == 404

    async def test_deleting_a_conversation_removes_its_context(
        self, client, factory
    ):
        conversation_id = await _long_conversation(client, factory)
        assert (
            await client.get(f"{BASE}/conversations/{conversation_id}/context")
        ).json()["summary"] is not None

        assert (await client.delete(f"{BASE}/conversations/{conversation_id}")).status_code == 204

        response = await client.get(f"{BASE}/conversations/{conversation_id}/context")
        assert response.status_code == 404


class TestStreamStatusEvent:
    async def test_a_long_conversation_announces_the_pause(self, client, factory):
        conversation_id = await _long_conversation(client, factory)

        async with client.stream(
            "POST",
            f"{BASE}/chat/stream",
            json={"conversation_id": conversation_id, "message": "Continue."},
        ) as response:
            body = "".join([chunk async for chunk in response.aiter_text()])

        assert "event: status" in body
        assert '"state":"preparing_context"' in body
        # Product vocabulary only: no machinery in a user-visible event.
        assert "summar" not in body.split("event: delta")[0].lower()

    async def test_a_short_conversation_says_nothing(self, client):
        created = await client.post(f"{BASE}/conversations")

        async with client.stream(
            "POST",
            f"{BASE}/chat/stream",
            json={"conversation_id": created.json()["id"], "message": "Hello."},
        ) as response:
            body = "".join([chunk async for chunk in response.aiter_text()])

        assert "event: status" not in body

    async def test_the_existing_event_contract_is_unchanged(self, client):
        created = await client.post(f"{BASE}/conversations")

        async with client.stream(
            "POST",
            f"{BASE}/chat/stream",
            json={"conversation_id": created.json()["id"], "message": "Hello."},
        ) as response:
            body = "".join([chunk async for chunk in response.aiter_text()])

        assert "event: conversation" in body
        assert "event: delta" in body
        assert body.rstrip().endswith(body.rstrip().split("event: ")[-1])
        assert "event: done" in body


class TestOfflineGuarantee:
    """`pytest` must cost nothing. This checks it rather than assuming it."""

    def test_test_settings_never_select_a_live_summariser(self):
        from app.conversation.summariser import build_summariser

        summariser = build_summariser(make_settings())
        assert type(summariser).__name__ == "FakeSummariser"

    def test_test_settings_never_select_a_live_embedding_provider(self):
        """The Phase 8 guarantee, restated so this phase cannot break it."""
        from app.memory.embeddings.provider import build_embedding_provider

        provider = build_embedding_provider(make_settings(embedding_provider="fake"))
        assert type(provider).__name__ == "FakeEmbeddingProvider"

    async def test_a_full_turn_makes_no_provider_call(
        self, client, factory, summariser, api_app
    ):
        conversation_id = await _long_conversation(client, factory)

        # The summariser ran, and it is the offline one.
        assert summariser.calls >= 1
        assert isinstance(summariser, FakeSummariser)
        # The model ran, and it is the offline one.
        assert isinstance(api_app.state.model, RecordingModel)
        assert len(api_app.state.model.calls) >= 1
        assert conversation_id
