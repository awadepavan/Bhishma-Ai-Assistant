"""Embedding persistence, caching and failure behaviour.

Every test here runs against the deterministic fake provider. `pytest` makes
zero external requests of any kind — chat or embedding.
"""

from __future__ import annotations

import pytest

from app.exceptions import ConfigurationError
from app.memory.embeddings.provider import (
    FakeEmbeddingProvider,
    NullEmbeddingProvider,
    content_hash,
)
from app.memory.embeddings.service import EmbeddingService
from app.memory.embeddings.vectors import unpack
from app.memory.schemas import MemoryCandidate, MemoryCategory, MemorySource
from app.memory.service import MemoryService


async def _remember(service: MemoryService, content: str, category=MemoryCategory.preference):
    return await service.remember(
        MemoryCandidate(
            content=content, category=category, source=MemorySource.explicit_user
        )
    )


class TestFakeProvider:
    async def test_is_deterministic(self) -> None:
        provider = FakeEmbeddingProvider()
        first = await provider.embed(["User prefers practical examples."])
        second = await provider.embed(["User prefers practical examples."])
        # A random provider would make every semantic test flaky by design.
        assert first == second

    async def test_produces_unit_vectors(self) -> None:
        provider = FakeEmbeddingProvider()
        [vector] = await provider.embed(["User enjoys hiking."])
        assert pytest.approx(sum(value**2 for value in vector) ** 0.5) == 1.0

    async def test_returns_one_vector_per_input_in_order(self) -> None:
        provider = FakeEmbeddingProvider()
        vectors = await provider.embed(["alpha", "beta", "gamma"])
        assert len(vectors) == 3
        assert vectors[0] != vectors[1]

    async def test_empty_input_makes_no_call(self) -> None:
        provider = FakeEmbeddingProvider()
        assert await provider.embed([]) == []
        assert provider.calls == 0


class TestNullProvider:
    async def test_refuses_to_embed(self) -> None:
        with pytest.raises(ConfigurationError):
            await NullEmbeddingProvider().embed(["anything"])

    def test_service_reports_itself_disabled(self) -> None:
        service = EmbeddingService(NullEmbeddingProvider())
        assert not service.enabled
        assert not service.available


class TestContentHash:
    def test_ignores_formatting_differences(self) -> None:
        # Re-embedding because a full stop moved would be pure waste.
        assert content_hash("User likes Python.") == content_hash("user likes python")

    def test_differs_for_different_content(self) -> None:
        assert content_hash("User likes Python.") != content_hash("User likes Rust.")


class TestPersistence:
    async def test_creating_a_memory_stores_an_embedding(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User prefers practical examples.")
        assert await service.sync_embedding(decision.memory_id)

        async with factory() as session:
            vectors = await fake_embeddings.load_vectors(session, [decision.memory_id])
        assert decision.memory_id in vectors
        assert len(vectors[decision.memory_id]) == fake_embeddings.provider.info.dimensions

    async def test_embedding_is_reused_across_service_instances(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.")
        await service.sync_embedding(decision.memory_id)
        calls_after_first = fake_embeddings.provider.calls

        # A new service over the same database, as if the process restarted.
        reopened = MemoryService(factory, embeddings=fake_embeddings)
        await reopened.sync_embedding(decision.memory_id)

        # The stored vector is still current, so nothing was re-embedded.
        assert fake_embeddings.provider.calls == calls_after_first

    async def test_unchanged_content_is_not_re_embedded(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User wants concise explanations.")
        await service.sync_embedding(decision.memory_id)
        before = fake_embeddings.provider.calls

        await service.sync_embedding(decision.memory_id)
        assert fake_embeddings.provider.calls == before

    async def test_edited_content_replaces_the_vector(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User is learning FastAPI.", MemoryCategory.learning)
        await service.sync_embedding(decision.memory_id)

        async with factory() as session:
            original = (await fake_embeddings.load_vectors(session, [decision.memory_id]))[
                decision.memory_id
            ]

        await service.update(decision.memory_id, content="User is learning Django.")
        await service.sync_embedding(decision.memory_id)

        async with factory() as session:
            updated = (await fake_embeddings.load_vectors(session, [decision.memory_id]))[
                decision.memory_id
            ]
        assert updated != original

    async def test_one_row_per_memory(self, factory, fake_embeddings) -> None:
        """Re-embedding replaces rather than accumulating."""
        import sqlalchemy as sa

        from app.database.models import MemoryEmbedding

        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.")
        for _ in range(3):
            await service.update(decision.memory_id, content=f"User enjoys hiking {_}.")
            await service.sync_embedding(decision.memory_id)

        async with factory() as session:
            count = await session.scalar(
                sa.select(sa.func.count()).select_from(MemoryEmbedding)
            )
        assert count == 1

    async def test_vectors_from_another_model_are_ignored(
        self, factory, fake_embeddings
    ) -> None:
        """A different vector space is meaningless, not merely less accurate."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.")
        await service.sync_embedding(decision.memory_id)

        other = EmbeddingService(FakeEmbeddingProvider(model="different-model-002"))
        async with factory() as session:
            assert await other.load_vectors(session, [decision.memory_id]) == {}

    async def test_a_changed_model_marks_everything_stale(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.")
        await service.sync_embedding(decision.memory_id)

        other = EmbeddingService(FakeEmbeddingProvider(model="different-model-002"))
        async with factory() as session:
            memory = await service._repo(session).get(decision.memory_id)
            assert not await other.is_current(session, memory)
            assert await other.stale_or_missing(session, [memory]) == [memory]

    async def test_stored_vector_round_trips_exactly(self, factory, fake_embeddings) -> None:
        import sqlalchemy as sa

        from app.database.models import MemoryEmbedding

        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.")
        await service.sync_embedding(decision.memory_id)

        async with factory() as session:
            row = await session.scalar(sa.select(MemoryEmbedding))
            stored = unpack(row.embedding)

        [expected] = await fake_embeddings.provider.embed(["User enjoys hiking."])
        assert stored == pytest.approx(expected, abs=1e-6)


class TestQueryCache:
    async def test_repeated_query_is_embedded_once(self, fake_embeddings) -> None:
        await fake_embeddings.embed_query("what do I like?")
        await fake_embeddings.embed_query("what do I like?")

        assert fake_embeddings.diagnostics.query_embedding_calls == 1
        assert fake_embeddings.diagnostics.embedding_cache_hits == 1

    async def test_cache_ignores_formatting(self, fake_embeddings) -> None:
        await fake_embeddings.embed_query("What do I like?")
        await fake_embeddings.embed_query("what do i like")
        assert fake_embeddings.diagnostics.query_embedding_calls == 1

    async def test_different_queries_are_embedded_separately(self, fake_embeddings) -> None:
        await fake_embeddings.embed_query("what do I like?")
        await fake_embeddings.embed_query("what am I building?")
        assert fake_embeddings.diagnostics.query_embedding_calls == 2

    async def test_blank_query_makes_no_call(self, fake_embeddings) -> None:
        assert await fake_embeddings.embed_query("   ") is None
        assert fake_embeddings.provider.calls == 0

    async def test_cache_is_bounded(self, fake_embeddings) -> None:
        from app.memory.embeddings.service import _QueryCache

        cache = _QueryCache(capacity=2)
        cache.put("a", [1.0])
        cache.put("b", [2.0])
        cache.put("c", [3.0])
        # Oldest evicted; the cache cannot grow without limit.
        assert cache.get("a") is None
        assert cache.get("c") == [3.0]


class TestBatching:
    async def test_texts_are_sent_in_batches(self, fake_embeddings) -> None:
        vectors = await fake_embeddings.embed_texts([f"memory {index}" for index in range(10)])
        assert vectors is not None
        assert len(vectors) == 10
        # batch_size is 4, so 10 inputs is three requests, not ten.
        assert fake_embeddings.provider.calls == 3
        assert fake_embeddings.diagnostics.memory_embedding_calls == 3

    async def test_empty_batch_makes_no_call(self, fake_embeddings) -> None:
        assert await fake_embeddings.embed_texts([]) == []
        assert fake_embeddings.provider.calls == 0


class TestFailureHandling:
    async def test_provider_failure_returns_none_rather_than_raising(
        self, failing_embeddings
    ) -> None:
        # An enhancement must never break the caller.
        assert await failing_embeddings.embed_query("anything") is None
        assert failing_embeddings.diagnostics.embedding_failures == 1

    async def test_failed_query_is_not_cached(self, failing_embeddings) -> None:
        await failing_embeddings.embed_query("anything")
        await failing_embeddings.embed_query("anything")
        # Both attempts really happened: a failure must not poison the cache
        # with a permanent "no vector" answer.
        assert failing_embeddings.provider.attempts == 2

    async def test_quota_error_starts_a_cooldown(self, quota_exhausted_embeddings) -> None:
        assert quota_exhausted_embeddings.available
        assert await quota_exhausted_embeddings.embed_query("anything") is None

        # Retrying a daily quota on every message would be pointless traffic.
        assert not quota_exhausted_embeddings.available
        assert await quota_exhausted_embeddings.embed_query("something else") is None
        assert quota_exhausted_embeddings.provider.attempts == 1

    async def test_sync_embedding_survives_provider_failure(
        self, factory, failing_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=failing_embeddings)
        decision = await _remember(service, "User enjoys hiking.")

        assert not await service.sync_embedding(decision.memory_id)
        # The memory itself is untouched: the write succeeded, only the
        # optimisation did not.
        assert await service.get(decision.memory_id) is not None
