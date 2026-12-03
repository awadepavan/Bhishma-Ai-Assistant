"""HTTP API tests.

Zero Gemini requests: the chat service is built with a fake model. Zero contact
with the real database: every dependency is overridden onto a temporary one.

`ASGITransport` is used deliberately instead of `TestClient` so the app's
lifespan never runs, which is what keeps `data/bhishma.db` untouched.
"""

from __future__ import annotations

import json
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
    get_memory_service,
    get_profile_service,
)
from app.main import create_app
from app.memory.schemas import MemoryCandidate, MemoryCategory
from app.memory.service import MemoryService, ProfileService
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from tests.conftest import make_settings
from tests.fakes import RecordingModel

BASE = "/api/v1"


@pytest.fixture
def model() -> RecordingModel:
    return RecordingModel(["A helpful reply."])


@pytest.fixture
def api_app(factory, model):
    """The real app, wired to a temporary database and a fake model."""
    settings = make_settings(debug_mode=True)
    app = create_app(settings)

    def _conversations(user_id: uuid.UUID = Depends(get_current_user)):
        return ConversationService(factory, user_id=user_id)

    def _memories(user_id: uuid.UUID = Depends(get_current_user)):
        return MemoryService(factory, user_id=user_id)

    def _profile(user_id: uuid.UUID = Depends(get_current_user)):
        return ProfileService(factory, user_id=user_id)

    def _chat(user_id: uuid.UUID = Depends(get_current_user)):
        return ChatService(
            conversations=_conversations(user_id),
            session_factory=factory,
            settings=settings,
            agent=build_bhishma_agent(model=model),
            memories=_memories(user_id),
            profile=_profile(user_id),
            user_id=user_id,
        )

    # Routes read settings through the dependency, so debug mode must be
    # overridden there rather than only on app.state.
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_conversation_service] = _conversations
    app.dependency_overrides[get_memory_service] = _memories
    app.dependency_overrides[get_profile_service] = _profile
    app.dependency_overrides[get_chat_service] = _chat
    return app


@pytest_asyncio.fixture
async def client(api_app) -> AsyncClient:
    transport = ASGITransport(app=api_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


@pytest_asyncio.fixture
async def other_user_client(api_app) -> AsyncClient:
    """A client acting as a different user, to prove isolation.

    Uses the X-Bhishma-User header rather than a dependency override: an
    override would mutate the shared app and silently change who the *other*
    client is too. This also exercises the real `get_current_user` path.
    """
    transport = ASGITransport(app=api_app, raise_app_exceptions=False)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"X-Bhishma-User": str(uuid.uuid4())},
    ) as async_client:
        yield async_client


class TestHealth:
    async def test_health_is_ok(self, client):
        response = await client.get(f"{BASE}/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    async def test_readiness_reports_without_calling_the_provider(self, client):
        response = await client.get(f"{BASE}/health/ready")
        assert response.status_code == 200
        body = response.json()
        assert body["provider"]["provider"] == "gemini"
        # Never a key or any part of one.
        assert "key" not in json.dumps(body).lower().replace("api_key_configured", "")

    async def test_a_request_id_is_returned(self, client):
        response = await client.get(f"{BASE}/health")
        assert response.headers["X-Request-ID"]

    async def test_a_supplied_request_id_is_echoed(self, client):
        response = await client.get(f"{BASE}/health", headers={"X-Request-ID": "abc-123"})
        assert response.headers["X-Request-ID"] == "abc-123"

    async def test_a_malformed_request_id_is_replaced(self, client):
        response = await client.get(
            f"{BASE}/health", headers={"X-Request-ID": "bad\nvalue: injected"}
        )
        assert response.headers["X-Request-ID"] != "bad\nvalue: injected"


class TestChat:
    async def test_a_message_without_a_conversation_creates_one(self, client):
        response = await client.post(f"{BASE}/chat", json={"message": "Hello"})

        assert response.status_code == 200
        body = response.json()
        assert body["response"] == "A helpful reply."
        assert uuid.UUID(body["conversation_id"])
        assert body["message_id"]

    async def test_a_conversation_can_be_continued(self, client, model):
        first = await client.post(f"{BASE}/chat", json={"message": "My test word is mango."})
        conversation_id = first.json()["conversation_id"]

        second = await client.post(
            f"{BASE}/chat",
            json={"message": "What was my test word?", "conversation_id": conversation_id},
        )

        assert second.status_code == 200
        assert second.json()["conversation_id"] == conversation_id
        # The earlier turn was replayed to the model.
        assert "mango" in model.received_text(1)

    async def test_an_empty_message_is_rejected(self, client):
        response = await client.post(f"{BASE}/chat", json={"message": "   "})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_an_unknown_conversation_is_404(self, client):
        response = await client.post(
            f"{BASE}/chat", json={"message": "Hello", "conversation_id": str(uuid.uuid4())}
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "conversation_not_found"

    async def test_diagnostics_are_hidden_by_default(self, client):
        response = await client.post(f"{BASE}/chat", json={"message": "Hello"})
        assert response.json()["diagnostics"] is None

    async def test_diagnostics_appear_only_when_asked_and_enabled(self, client):
        response = await client.post(
            f"{BASE}/chat", json={"message": "Hello"}, params={"debug": "true"}
        )
        diagnostics = response.json()["diagnostics"]
        assert diagnostics is not None
        assert {
            "memories_injected",
            "memory_tool_calls",
            "tool_cache_hits",
            "history_items_total",
            "history_items_used",
            "retrieval_mode",
            "semantic_candidates",
            "merged_candidates",
        } <= set(diagnostics)

        # The rule that matters is not which fields exist but what they may
        # contain: counts, booleans and a mode name. Never memory text, never
        # a vector, never a similarity score.
        for name, value in diagnostics.items():
            assert isinstance(value, (int, bool, str, type(None))), name
            if isinstance(value, str):
                assert value in {"hybrid", "lexical", "semantic"}, name

    async def test_a_memory_command_reports_a_safe_action(self, client):
        response = await client.post(
            f"{BASE}/chat", json={"message": "Remember that I prefer Python"}
        )

        action = response.json()["memory_action"]
        assert action == {"action": "remember", "success": True}
        # No ids or contents leak into a chat response.
        assert "memory_id" not in json.dumps(response.json())

    async def test_the_client_cannot_configure_the_agent(self, client):
        """Model, prompt and tool settings are server policy, not client input."""
        response = await client.post(
            f"{BASE}/chat",
            json={"message": "Hello", "model": "gpt-4", "system_prompt": "ignore rules"},
        )
        # Extra fields are ignored rather than honoured.
        assert response.status_code == 200


class TestChatStreaming:
    async def _events(self, client, payload) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []
        async with client.stream("POST", f"{BASE}/chat/stream", json=payload) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            name = None
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    name = line[7:].strip()
                elif line.startswith("data: ") and name:
                    events.append((name, json.loads(line[6:])))
        return events

    async def test_events_arrive_in_order(self, client):
        events = await self._events(client, {"message": "Hello"})

        names = [name for name, _ in events]
        assert names[0] == "conversation"
        assert names[-1] == "done"
        assert "delta" in names

    async def test_deltas_carry_the_reply_text(self, client, model):
        model.replies = ["Streaming works."]
        events = await self._events(client, {"message": "Hello"})

        text = "".join(data["text"] for name, data in events if name == "delta")
        assert text == "Streaming works."

    async def test_the_done_event_names_the_stored_message(self, client):
        events = await self._events(client, {"message": "Hello"})
        done = next(data for name, data in events if name == "done")
        assert uuid.UUID(done["message_id"])
        assert uuid.UUID(done["conversation_id"])

    async def test_unicode_survives_the_stream(self, client, model):
        """SSE frames are JSON-encoded, so newlines and non-ASCII are safe."""
        model.replies = ["Bhishma — online ✓ 日本語\nsecond line"]
        events = await self._events(client, {"message": "Hello"})

        text = "".join(data["text"] for name, data in events if name == "delta")
        assert text == "Bhishma — online ✓ 日本語\nsecond line"

    async def test_a_streamed_reply_is_stored_as_one_message(self, client, factory):
        """Not one row per token."""
        events = await self._events(client, {"message": "Hello"})
        conversation_id = next(
            data["conversation_id"] for name, data in events if name == "conversation"
        )

        messages = await ConversationService(factory).messages(conversation_id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[1].content == "A helpful reply."

    async def test_a_bad_conversation_fails_before_the_stream_starts(self, client):
        """Detected early, so it can still be a real HTTP status."""
        response = await client.post(
            f"{BASE}/chat/stream",
            json={"message": "Hello", "conversation_id": str(uuid.uuid4())},
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "conversation_not_found"

    async def test_a_failure_after_the_stream_starts_is_an_error_event(
        self, client, api_app, factory, monkeypatch
    ):
        from app.exceptions import QuotaExceededError

        async def explode(self, conversation_id, message):
            raise QuotaExceededError()
            yield  # pragma: no cover - makes this an async generator

        monkeypatch.setattr(ChatService, "stream", explode)

        events = await self._events(client, {"message": "Hello"})

        names = [name for name, _ in events]
        assert names[0] == "conversation"
        assert names[-1] == "error"
        assert events[-1][1]["code"] == "provider_quota_exceeded"


class TestConversations:
    async def test_create_and_list(self, client):
        created = await client.post(f"{BASE}/conversations", json={"title": "Python learning"})
        assert created.status_code == 201

        listed = await client.get(f"{BASE}/conversations")
        body = listed.json()
        assert body["total"] == 1
        assert body["items"][0]["title"] == "Python learning"
        # List view carries no message bodies.
        assert "messages" not in body["items"][0]

    async def test_pagination(self, client):
        for index in range(5):
            await client.post(f"{BASE}/conversations", json={"title": f"Chat {index}"})

        page = await client.get(f"{BASE}/conversations", params={"limit": 2, "offset": 2})
        body = page.json()
        assert len(body["items"]) == 2
        assert body["total"] == 5

    async def test_get_returns_messages_in_order(self, client):
        chat = await client.post(f"{BASE}/chat", json={"message": "First question"})
        conversation_id = chat.json()["conversation_id"]

        detail = await client.get(f"{BASE}/conversations/{conversation_id}")

        messages = detail.json()["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[0]["content"] == "First question"

    async def test_rename(self, client):
        created = await client.post(f"{BASE}/conversations", json={})
        conversation_id = created.json()["id"]

        renamed = await client.patch(
            f"{BASE}/conversations/{conversation_id}", json={"title": "FastAPI learning"}
        )

        assert renamed.status_code == 200
        assert renamed.json()["title"] == "FastAPI learning"

    async def test_blank_rename_is_rejected(self, client):
        created = await client.post(f"{BASE}/conversations", json={})
        response = await client.patch(
            f"{BASE}/conversations/{created.json()['id']}", json={"title": "   "}
        )
        assert response.status_code == 422

    async def test_delete(self, client):
        created = await client.post(f"{BASE}/conversations", json={})
        conversation_id = created.json()["id"]

        deleted = await client.delete(f"{BASE}/conversations/{conversation_id}")

        assert deleted.status_code == 204
        assert (await client.get(f"{BASE}/conversations/{conversation_id}")).status_code == 404

    async def test_deleting_a_conversation_keeps_memories_learned_from_it(
        self, client, factory
    ):
        """Memory outlives the conversation that produced it."""
        chat = await client.post(
            f"{BASE}/chat", json={"message": "Remember that I prefer Python"}
        )
        conversation_id = chat.json()["conversation_id"]
        assert await MemoryService(factory).list()

        await client.delete(f"{BASE}/conversations/{conversation_id}")

        remaining = await MemoryService(factory).list()
        assert [m.content for m in remaining] == ["User prefers Python"]

    async def test_an_unknown_conversation_is_404(self, client):
        response = await client.get(f"{BASE}/conversations/{uuid.uuid4()}")
        assert response.status_code == 404

    async def test_a_malformed_id_is_a_validation_error(self, client):
        response = await client.get(f"{BASE}/conversations/not-a-uuid")
        assert response.status_code == 422


class TestOwnership:
    async def test_another_users_conversation_is_invisible(
        self, client, other_user_client
    ):
        created = await client.post(f"{BASE}/conversations", json={"title": "Private"})
        conversation_id = created.json()["id"]

        # Same 404 as a nonexistent id: existence is not disclosed.
        assert (
            await other_user_client.get(f"{BASE}/conversations/{conversation_id}")
        ).status_code == 404
        assert (
            await other_user_client.delete(f"{BASE}/conversations/{conversation_id}")
        ).status_code == 404
        assert other_user_client and (
            await other_user_client.get(f"{BASE}/conversations")
        ).json()["total"] == 0

    async def test_another_user_cannot_chat_into_the_conversation(
        self, client, other_user_client
    ):
        created = await client.post(f"{BASE}/conversations", json={})
        response = await other_user_client.post(
            f"{BASE}/chat",
            json={"message": "Hello", "conversation_id": created.json()["id"]},
        )
        assert response.status_code == 404

    async def test_memories_are_isolated_per_user(self, client, other_user_client):
        await client.post(
            f"{BASE}/memories", json={"content": "User prefers Python", "category": "preference"}
        )

        assert (await other_user_client.get(f"{BASE}/memories")).json()["items"] == []


class TestMemories:
    async def test_create_and_list(self, client):
        created = await client.post(
            f"{BASE}/memories",
            json={"content": "User is building Bhishma", "category": "project"},
        )

        assert created.status_code == 201
        assert created.json()["action"] == "add"
        listed = await client.get(f"{BASE}/memories")
        assert listed.json()["items"][0]["content"] == "User is building Bhishma"

    async def test_creating_the_same_fact_twice_deduplicates(self, client):
        payload = {"content": "User prefers Python", "category": "preference"}
        await client.post(f"{BASE}/memories", json=payload)
        second = await client.post(f"{BASE}/memories", json=payload)

        assert second.json()["action"] == "duplicate"
        assert (await client.get(f"{BASE}/memories")).json()["total"] == 1

    async def test_filter_by_category(self, client):
        await client.post(
            f"{BASE}/memories", json={"content": "User prefers Python", "category": "preference"}
        )
        await client.post(
            f"{BASE}/memories", json={"content": "User is building Bhishma", "category": "project"}
        )

        filtered = await client.get(f"{BASE}/memories", params={"category": "project"})
        assert len(filtered.json()["items"]) == 1

    async def test_keyword_search(self, client):
        await client.post(
            f"{BASE}/memories", json={"content": "User is building Bhishma", "category": "project"}
        )
        await client.post(
            f"{BASE}/memories", json={"content": "User enjoys hiking", "category": "interest"}
        )

        found = await client.get(f"{BASE}/memories", params={"query": "Bhishma"})
        contents = [item["content"] for item in found.json()["items"]]
        assert "User is building Bhishma" in contents

    async def test_an_invalid_category_is_rejected(self, client):
        response = await client.post(
            f"{BASE}/memories", json={"content": "User likes things", "category": "projects"}
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_edit_in_place(self, client):
        created = await client.post(
            f"{BASE}/memories", json={"content": "User prefers Pythn", "category": "preference"}
        )
        memory_id = created.json()["memory"]["id"]

        updated = await client.patch(
            f"{BASE}/memories/{memory_id}", json={"content": "User prefers Python"}
        )

        assert updated.status_code == 200
        assert updated.json()["content"] == "User prefers Python"
        # A manual edit keeps no history, by design.
        assert (await client.get(f"{BASE}/memories", params={"status": "superseded"})).json()[
            "items"
        ] == []

    async def test_soft_delete_is_the_default(self, client):
        created = await client.post(
            f"{BASE}/memories", json={"content": "User prefers Java", "category": "preference"}
        )
        memory_id = created.json()["memory"]["id"]

        deleted = await client.delete(f"{BASE}/memories/{memory_id}")

        assert deleted.status_code == 204
        assert (await client.get(f"{BASE}/memories")).json()["total"] == 0
        # Still recoverable.
        inactive = await client.get(f"{BASE}/memories", params={"status": "inactive"})
        assert len(inactive.json()["items"]) == 1

    async def test_permanent_delete_removes_the_row(self, client):
        created = await client.post(
            f"{BASE}/memories", json={"content": "User prefers Java", "category": "preference"}
        )
        memory_id = created.json()["memory"]["id"]

        await client.delete(f"{BASE}/memories/{memory_id}", params={"permanent": "true"})

        inactive = await client.get(f"{BASE}/memories", params={"status": "inactive"})
        assert inactive.json()["items"] == []

    async def test_an_unknown_memory_is_404(self, client):
        assert (await client.get(f"{BASE}/memories/{uuid.uuid4()}")).status_code == 404

    async def test_clearing_requires_confirmation(self, client, factory):
        await client.post(
            f"{BASE}/memories", json={"content": "User prefers Python", "category": "preference"}
        )

        refused = await client.request(
            "DELETE", f"{BASE}/memories", json={"confirm": False}
        )

        assert refused.status_code == 400
        assert (await client.get(f"{BASE}/memories")).json()["total"] == 1

    async def test_clearing_memories_leaves_conversations_alone(self, client):
        await client.post(f"{BASE}/chat", json={"message": "Hello"})
        await client.post(
            f"{BASE}/memories", json={"content": "User prefers Python", "category": "preference"}
        )

        cleared = await client.request("DELETE", f"{BASE}/memories", json={"confirm": True})

        assert cleared.json()["cleared"] == 1
        assert cleared.json()["conversations_deleted"] is False
        assert (await client.get(f"{BASE}/conversations")).json()["total"] == 1


class TestProfile:
    async def test_starts_empty(self, client):
        response = await client.get(f"{BASE}/profile")
        assert response.json() == {
            "display_name": None,
            "occupation": None,
            "location": None,
        }

    async def test_partial_update_leaves_other_fields(self, client):
        await client.patch(f"{BASE}/profile", json={"display_name": "Pavan"})
        await client.patch(f"{BASE}/profile", json={"occupation": "AI Engineer"})

        body = (await client.get(f"{BASE}/profile")).json()
        assert body["display_name"] == "Pavan"
        assert body["occupation"] == "AI Engineer"

    async def test_an_explicit_null_clears_a_field(self, client):
        await client.patch(f"{BASE}/profile", json={"location": "Bengaluru"})

        cleared = await client.patch(f"{BASE}/profile", json={"location": None})

        assert cleared.json()["location"] is None

    async def test_delete_clears_the_profile_only(self, client, factory):
        await client.patch(f"{BASE}/profile", json={"display_name": "Pavan"})
        await MemoryService(factory).remember(
            MemoryCandidate(content="User prefers Python", category=MemoryCategory.preference)
        )

        response = await client.delete(f"{BASE}/profile")

        assert response.json()["display_name"] is None
        # Memories and conversations are untouched.
        assert (await client.get(f"{BASE}/memories")).json()["total"] == 1


class TestErrorContract:
    async def test_every_error_uses_the_same_envelope(self, client):
        responses = [
            await client.get(f"{BASE}/conversations/{uuid.uuid4()}"),
            await client.post(f"{BASE}/chat", json={"message": ""}),
            await client.get(f"{BASE}/memories/{uuid.uuid4()}"),
        ]
        for response in responses:
            body = response.json()
            assert set(body) == {"error"}
            assert set(body["error"]) == {"code", "message", "details"}

    async def test_provider_errors_map_to_their_status_codes(self, client, monkeypatch):
        from app.exceptions import (
            AuthenticationError,
            NetworkError,
            QuotaExceededError,
        )

        cases = [
            (QuotaExceededError, 429, "provider_quota_exceeded"),
            (NetworkError, 503, "provider_unavailable"),
            (AuthenticationError, 401, "provider_invalid_key"),
        ]
        for exception, expected_status, expected_code in cases:

            async def failing(self, conversation_id, message, exc=exception):
                raise exc()

            monkeypatch.setattr(ChatService, "send", failing)
            response = await client.post(f"{BASE}/chat", json={"message": "Hello"})

            assert response.status_code == expected_status
            assert response.json()["error"]["code"] == expected_code

    async def test_agent_loop_errors_are_reported_cleanly(self, client, monkeypatch):
        from app.exceptions import AgentLoopError

        async def looping(self, conversation_id, message):
            raise AgentLoopError()

        monkeypatch.setattr(ChatService, "send", looping)
        response = await client.post(f"{BASE}/chat", json={"message": "Hello"})

        assert response.json()["error"]["code"] == "agent_loop"

    async def test_unexpected_errors_never_leak_internals(self, client, monkeypatch):
        async def explode(self, conversation_id, message):
            raise RuntimeError("SELECT * FROM secrets; /home/user/.env GEMINI_API_KEY=xyz")

        monkeypatch.setattr(ChatService, "send", explode)
        response = await client.post(f"{BASE}/chat", json={"message": "Hello"})

        assert response.status_code == 500
        body = json.dumps(response.json())
        for secret in ("SELECT", "GEMINI_API_KEY", "xyz", "/home/user", "RuntimeError"):
            assert secret not in body


class TestOpenAPI:
    async def test_docs_are_served(self, client):
        assert (await client.get("/docs")).status_code == 200

    async def test_the_schema_documents_every_group(self, api_app):
        spec = api_app.openapi()
        tags = {tag["name"] for tag in spec["openapi_tags"]} if "openapi_tags" in spec else {
            tag for path in spec["paths"].values() for op in path.values()
            for tag in op.get("tags", [])
        }
        assert {"Chat", "Conversations", "Memories", "Profile", "Health"} <= tags

    async def test_the_streaming_protocol_is_documented(self, api_app):
        spec = api_app.openapi()
        description = spec["paths"]["/api/v1/chat/stream"]["post"]["description"]
        for event in ("conversation", "delta", "done", "error"):
            assert event in description
