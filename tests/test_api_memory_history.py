"""The correction endpoint and the memory history views.

Every test here is pure database work through the HTTP layer: no chat request
and no embedding request is made by any of them.
"""

from __future__ import annotations

import uuid

import pytest
import pytest_asyncio
from fastapi import Depends
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import (
    get_app_settings,
    get_current_user,
    get_memory_service,
)
from app.main import create_app
from app.memory.service import MemoryService
from tests.conftest import make_settings


@pytest.fixture
def memory_app(factory):
    """The real app with only the memory service redirected at a test database."""
    settings = make_settings(debug_mode=True)
    app = create_app(settings)

    def _memories(user_id: uuid.UUID = Depends(get_current_user)):
        return MemoryService(factory, user_id=user_id)

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_memory_service] = _memories
    return app


@pytest_asyncio.fixture
async def client(memory_app) -> AsyncClient:
    transport = ASGITransport(app=memory_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


@pytest_asyncio.fixture
async def other_user_client(memory_app) -> AsyncClient:
    transport = ASGITransport(app=memory_app, raise_app_exceptions=False)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"X-Bhishma-User": str(uuid.uuid4())},
    ) as async_client:
        yield async_client


async def _create(client: AsyncClient, content: str, category: str = "career") -> str:
    response = await client.post(
        "/api/v1/memories", json={"content": content, "category": category}
    )
    assert response.status_code == 201, response.text
    return response.json()["memory"]["id"]


class TestCorrectionEndpoint:
    async def test_correction_returns_both_halves(self, client: AsyncClient) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")

        response = await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as an AI Engineer."},
        )
        assert response.status_code == 200, response.text
        body = response.json()

        assert body["memory"]["content"] == "User works as an AI Engineer."
        assert body["memory"]["status"] == "active"
        assert body["superseded"]["content"] == "User works as a Web Developer."
        assert body["superseded"]["status"] == "superseded"

    async def test_the_relationship_is_described_in_words(self, client: AsyncClient) -> None:
        """The UI needs the wording, not an id it would have to resolve."""
        memory_id = await _create(client, "User works as a Web Developer.")
        response = await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as an AI Engineer."},
        )
        body = response.json()

        assert body["memory"]["replaces"] == "User works as a Web Developer."
        assert body["superseded"]["replaced_by"] == "User works as an AI Engineer."

    async def test_the_old_memory_leaves_the_active_list(self, client: AsyncClient) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")
        await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as an AI Engineer."},
        )

        active = await client.get("/api/v1/memories")
        contents = [item["content"] for item in active.json()["items"]]
        assert contents == ["User works as an AI Engineer."]

    async def test_the_old_memory_appears_under_superseded(self, client: AsyncClient) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")
        await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as an AI Engineer."},
        )

        history = await client.get("/api/v1/memories", params={"status": "superseded"})
        items = history.json()["items"]
        assert len(items) == 1
        assert items[0]["content"] == "User works as a Web Developer."
        assert items[0]["replaced_by"] == "User works as an AI Engineer."

    async def test_unknown_memory_is_a_clean_404(self, client: AsyncClient) -> None:
        response = await client.post(
            f"/api/v1/memories/{uuid.uuid4()}/correct", json={"content": "Anything."}
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"

    async def test_another_users_memory_is_the_same_404(
        self, client: AsyncClient, other_user_client: AsyncClient
    ) -> None:
        """Ownership failure must not be distinguishable from non-existence."""
        memory_id = await _create(client, "User works as a Web Developer.")

        response = await other_user_client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as a Chef."},
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"

        # And nothing changed for the real owner.
        owner_view = await client.get(f"/api/v1/memories/{memory_id}")
        assert owner_view.json()["status"] == "active"

    @pytest.mark.parametrize("content", ["", "   "])
    async def test_blank_content_is_rejected(self, client: AsyncClient, content: str) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")
        response = await client.post(
            f"/api/v1/memories/{memory_id}/correct", json={"content": content}
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    async def test_missing_content_is_rejected(self, client: AsyncClient) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")
        response = await client.post(f"/api/v1/memories/{memory_id}/correct", json={})
        assert response.status_code == 422

    async def test_correction_can_change_the_category(self, client: AsyncClient) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")
        response = await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User is studying design.", "category": "learning"},
        )
        assert response.json()["memory"]["category"] == "learning"


class TestPatchVersusCorrect:
    async def test_patch_edits_in_place_without_history(self, client: AsyncClient) -> None:
        """A typo fix leaves nothing worth keeping."""
        memory_id = await _create(client, "User works as a Web Develper.")

        response = await client.patch(
            f"/api/v1/memories/{memory_id}",
            json={"content": "User works as a Web Developer."},
        )
        assert response.status_code == 200
        assert response.json()["id"] == memory_id
        assert response.json()["status"] == "active"

        history = await client.get("/api/v1/memories", params={"status": "superseded"})
        assert history.json()["items"] == []

    async def test_correct_creates_a_new_memory(self, client: AsyncClient) -> None:
        memory_id = await _create(client, "User works as a Web Developer.")
        response = await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as an AI Engineer."},
        )
        # A different memory, because it is a different fact.
        assert response.json()["memory"]["id"] != memory_id


class TestStatusViews:
    async def test_active_is_the_default(self, client: AsyncClient) -> None:
        await _create(client, "User enjoys hiking.", category="interest")
        response = await client.get("/api/v1/memories")

        assert all(item["status"] == "active" for item in response.json()["items"])

    async def test_forgotten_memories_appear_under_inactive(
        self, client: AsyncClient
    ) -> None:
        memory_id = await _create(client, "User enjoys hiking.", category="interest")
        await client.delete(f"/api/v1/memories/{memory_id}")

        active = await client.get("/api/v1/memories")
        assert active.json()["items"] == []

        inactive = await client.get("/api/v1/memories", params={"status": "inactive"})
        assert len(inactive.json()["items"]) == 1

    async def test_archived_is_a_valid_status(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/memories", params={"status": "archived"})
        assert response.status_code == 200
        assert response.json()["items"] == []

    async def test_an_unknown_status_is_rejected(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/memories", params={"status": "nonsense"})
        assert response.status_code == 422

    async def test_active_memories_carry_no_history_fields(
        self, client: AsyncClient
    ) -> None:
        await _create(client, "User enjoys hiking.", category="interest")
        [item] = (await client.get("/api/v1/memories")).json()["items"]

        assert item["replaced_by"] is None
        assert item["replaces"] is None


class TestNoModelRequests:
    async def test_memory_management_never_calls_a_model(
        self, client: AsyncClient, monkeypatch
    ) -> None:
        """The cost guarantee, asserted rather than assumed."""
        import app.providers.registry as registry

        def forbidden(*args, **kwargs):
            raise AssertionError("memory management must not build a model client")

        monkeypatch.setattr(registry, "build_client", forbidden)
        monkeypatch.setattr(registry, "build_model", forbidden)

        memory_id = await _create(client, "User works as a Web Developer.")
        await client.post(
            f"/api/v1/memories/{memory_id}/correct",
            json={"content": "User works as an AI Engineer."},
        )
        await client.get("/api/v1/memories")
        await client.get("/api/v1/memories", params={"status": "superseded"})
        await client.get("/api/v1/memories", params={"query": "engineer"})
        await client.patch(f"/api/v1/memories/{memory_id}", json={"importance": 0.9})
