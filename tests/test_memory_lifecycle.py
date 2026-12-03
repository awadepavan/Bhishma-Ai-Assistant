"""Semantic deduplication, correction, and the memory lifecycle.

The deduplication tests here are the ones that matter most in this phase. A
system that merges on similarity alone will eventually overwrite "does not
like Java" with "likes Java" and call it tidying up.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.exceptions import DatabaseError
from app.memory.maintenance import (
    ARCHIVE_RELEVANCE_THRESHOLD,
    MemoryMaintenanceService,
    half_life_days,
    relevance_decay,
)
from app.memory.repository import MemoryRepository
from app.memory.schemas import (
    MemoryAction,
    MemoryCandidate,
    MemoryCategory,
    MemorySource,
    MemoryStatus,
)
from app.memory.service import MemoryService


async def _remember(
    service: MemoryService,
    content: str,
    category: MemoryCategory = MemoryCategory.preference,
):
    decision = await service.remember(
        MemoryCandidate(
            content=content, category=category, source=MemorySource.explicit_user
        )
    )
    if decision.memory_id and service.embeddings is not None:
        await service.sync_embedding(decision.memory_id)
    return decision


class TestSemanticDeduplication:
    async def test_paraphrase_is_recognised_as_a_duplicate(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _remember(service, "User prefers practical examples.")
        decision = await _remember(service, "User learns through hands-on exercises.")

        assert decision.action is MemoryAction.duplicate
        active = await service.list(status=MemoryStatus.active)
        assert len(active) == 1

    async def test_a_contradiction_is_never_merged(self, factory, fake_embeddings) -> None:
        """The failure case similarity alone cannot avoid."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _remember(service, "User likes Java.")
        decision = await _remember(service, "User does not like Java.")

        # Two separate facts, not a merge and not an overwrite. Which is true
        # is the user's business; silently discarding one is not.
        assert decision.action is MemoryAction.add
        assert len(await service.list(status=MemoryStatus.active)) == 2

    async def test_different_specifics_are_not_merged(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _remember(service, "User is working on Project A.", MemoryCategory.project)
        decision = await _remember(
            service, "User is working on Project B.", MemoryCategory.project
        )
        assert decision.action is MemoryAction.add

    async def test_different_kinds_of_fact_are_never_compared(
        self, factory, fake_embeddings
    ) -> None:
        """Category scoping, doing real work.

        "is learning Python" and "prefers Python" sit close together in vector
        space, and merging them would lose a real distinction. They are never
        compared because deduplication only ever runs within one category.
        """
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _remember(service, "User is learning Python.", MemoryCategory.learning)
        decision = await _remember(
            service, "User prefers Python.", MemoryCategory.preference
        )

        assert decision.action is MemoryAction.add
        assert len(await service.list(status=MemoryStatus.active)) == 2

    async def test_an_explicitly_additive_fact_is_never_merged(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _remember(service, "User is learning FastAPI.", MemoryCategory.learning)
        decision = await _remember(
            service, "User is also learning Django.", MemoryCategory.learning
        )
        assert decision.action is MemoryAction.add

    async def test_dedup_costs_no_extra_model_request(
        self, factory, fake_embeddings
    ) -> None:
        """One memory write must not become several provider requests."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _remember(service, "User prefers practical examples.")
        before = fake_embeddings.provider.calls

        await _remember(service, "User learns through hands-on exercises.")

        # One query embedding for the comparison. No chat request at all —
        # the merge decision itself is deterministic Python.
        assert fake_embeddings.provider.calls - before <= 2

    async def test_dedup_still_works_with_no_embeddings(self, factory) -> None:
        """Lexical deduplication is unaffected by semantic memory being off."""
        service = MemoryService(factory, embeddings=None)
        await _remember(service, "User prefers Python.")
        decision = await _remember(service, "user prefers python")

        assert decision.action is MemoryAction.duplicate


class TestCorrection:
    async def test_correction_supersedes_the_old_fact(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        original = await _remember(
            service, "User works as a Web Developer.", MemoryCategory.career
        )

        corrected = await service.correct(
            original.memory_id, content="User works as an AI Engineer."
        )
        assert corrected is not None
        assert corrected.content == "User works as an AI Engineer."
        assert corrected.status is MemoryStatus.active

        old = await service.get(original.memory_id)
        assert old.status is MemoryStatus.superseded

    async def test_the_relationship_is_recorded(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        original = await _remember(
            service, "User works as a Web Developer.", MemoryCategory.career
        )
        corrected = await service.correct(
            original.memory_id, content="User works as an AI Engineer."
        )

        async with factory() as session:
            repo = MemoryRepository(session)
            new = await repo.get(corrected.id)
            assert new.supersedes_memory_id == original.memory_id
            assert (await repo.superseded_by(original.memory_id)).id == corrected.id

    async def test_identical_content_changes_nothing(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        original = await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        result = await service.correct(
            original.memory_id, content="user enjoys hiking"
        )
        assert result.id == original.memory_id
        # No pointless supersession chain for a formatting difference.
        assert (await service.get(original.memory_id)).status is MemoryStatus.active

    async def test_correcting_a_missing_memory_returns_none(self, factory) -> None:
        service = MemoryService(factory)
        assert await service.correct(uuid.uuid4(), content="anything") is None

    async def test_another_users_memory_is_invisible(self, factory) -> None:
        owner = MemoryService(factory, user_id=uuid.uuid4())
        stranger = MemoryService(factory, user_id=uuid.uuid4())
        decision = await _remember(owner, "User enjoys hiking.", MemoryCategory.interest)

        # Not an error that reveals the memory exists: simply not found.
        assert await stranger.correct(decision.memory_id, content="Something else") is None
        assert (await owner.get(decision.memory_id)).status is MemoryStatus.active

    async def test_correction_is_atomic(self, factory, fake_embeddings, monkeypatch) -> None:
        """Neither half of a correction may land without the other."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        original = await _remember(
            service, "User works as a Web Developer.", MemoryCategory.career
        )

        async def explode(*args, **kwargs):
            raise RuntimeError("database failure midway through")

        monkeypatch.setattr(MemoryRepository, "create", explode)

        # session_scope wraps a non-domain failure as DatabaseError.
        with pytest.raises(DatabaseError):
            await service.correct(original.memory_id, content="User works as an AI Engineer.")

        # The old memory is still active: it was not retired without a
        # replacement to take its place.
        assert (await service.get(original.memory_id)).status is MemoryStatus.active
        assert len(await service.list(status=MemoryStatus.active)) == 1

    async def test_a_chain_of_corrections_is_walkable(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)

        first = await _remember(
            service, "User works as a Web Developer.", MemoryCategory.career
        )
        second = await service.correct(
            first.memory_id, content="User works as an AI Engineer."
        )
        third = await service.correct(
            second.id, content="User works as a Senior AI Engineer."
        )

        chain = await maintenance.supersession_chain(third.id)
        assert [memory.content for memory in chain] == [
            "User works as a Web Developer.",
            "User works as an AI Engineer.",
            "User works as a Senior AI Engineer.",
        ]

    async def test_chain_walk_survives_a_cycle(self, factory) -> None:
        """A corrupted chain must not hang the process."""
        service = MemoryService(factory)
        maintenance = MemoryMaintenanceService(factory)
        first = await _remember(service, "User enjoys hiking.", MemoryCategory.interest)
        second = await service.correct(first.memory_id, content="User enjoys climbing.")

        async with factory() as session:
            repo = MemoryRepository(session)
            older = await repo.get(first.memory_id)
            older.supersedes_memory_id = second.id  # deliberate cycle
            await session.commit()

        chain = await maintenance.supersession_chain(second.id)
        assert len(chain) == 2


class TestConfirmation:
    async def test_retrieval_is_not_confirmation(self, factory, fake_embeddings) -> None:
        """The distinction that keeps stale facts from living forever."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        await service.search("hiking", limit=5, record_access=True)

        async with factory() as session:
            memory = await MemoryRepository(session).get(decision.memory_id)
            assert memory.access_count > 0
            # Bhishma read it. The user did not reaffirm it.
            assert memory.last_confirmed_at is None

    async def test_restating_a_fact_confirms_it(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        async with factory() as session:
            memory = await MemoryRepository(session).get(decision.memory_id)
            assert memory.last_confirmed_at is not None


class TestDecay:
    def _memory(self, category: str, *, days_old: float, importance: float = 0.5):
        from app.database.models import Memory

        moment = datetime.now(timezone.utc) - timedelta(days=days_old)
        return Memory(
            content="something",
            normalized_content="something",
            category=category,
            source="explicit_user",
            status="active",
            importance=importance,
            confidence=0.8,
            access_count=0,
            created_at=moment,
            updated_at=moment,
        )

    def test_categories_age_at_different_rates(self) -> None:
        # A stated preference is close to permanent; this month's framework
        # is not.
        assert half_life_days("preference") > half_life_days("learning")
        assert half_life_days("personal") > half_life_days("project")

    def test_a_fresh_memory_is_fully_relevant(self) -> None:
        assert relevance_decay(self._memory("learning", days_old=0)) == pytest.approx(1.0, abs=1e-3)

    def test_an_old_learning_topic_decays(self) -> None:
        # 18 months of silence about a framework.
        assert relevance_decay(self._memory("learning", days_old=540)) < ARCHIVE_RELEVANCE_THRESHOLD

    def test_a_preference_of_the_same_age_does_not(self) -> None:
        assert relevance_decay(self._memory("preference", days_old=540)) > ARCHIVE_RELEVANCE_THRESHOLD

    def test_confirmation_resets_the_clock(self) -> None:
        memory = self._memory("learning", days_old=540)
        assert relevance_decay(memory) < ARCHIVE_RELEVANCE_THRESHOLD

        memory.last_confirmed_at = datetime.now(timezone.utc)
        assert relevance_decay(memory) == pytest.approx(1.0, abs=1e-3)


class TestArchival:
    async def test_an_old_memory_becomes_a_candidate(self, factory) -> None:
        service = MemoryService(factory)
        maintenance = MemoryMaintenanceService(factory)
        decision = await _remember(service, "User is learning Perl.", MemoryCategory.learning)

        async with factory() as session:
            memory = await MemoryRepository(session).get(decision.memory_id)
            memory.updated_at = datetime.now(timezone.utc) - timedelta(days=900)
            memory.importance = 0.4
            await session.commit()

        candidates = await maintenance.archive_candidates()
        assert [item.memory.id for item in candidates] == [decision.memory_id]

    async def test_an_important_memory_is_never_a_candidate(self, factory) -> None:
        service = MemoryService(factory)
        maintenance = MemoryMaintenanceService(factory)
        decision = await _remember(service, "User is learning Perl.", MemoryCategory.learning)

        async with factory() as session:
            memory = await MemoryRepository(session).get(decision.memory_id)
            memory.updated_at = datetime.now(timezone.utc) - timedelta(days=3000)
            memory.importance = 0.95
            await session.commit()

        # Age does not make something the user called important unimportant.
        assert await maintenance.archive_candidates() == []

    async def test_archiving_keeps_the_memory(self, factory) -> None:
        service = MemoryService(factory)
        maintenance = MemoryMaintenanceService(factory)
        decision = await _remember(service, "User is learning Perl.", MemoryCategory.learning)

        assert await maintenance.archive(decision.memory_id)
        stored = await service.get(decision.memory_id)
        # Retained and inspectable, just no longer used in answers.
        assert stored is not None
        assert stored.status is MemoryStatus.archived


class TestConsolidation:
    async def test_sources_are_superseded_rather_than_deleted(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)

        keep = await _remember(service, "User prefers practical examples.")
        extra = await service.remember(
            MemoryCandidate(
                content="User prefers concrete code examples.",
                category=MemoryCategory.preference,
                source=MemorySource.manual_profile,
            )
        )
        if extra.action is not MemoryAction.add:
            pytest.skip("deduplication already merged these; nothing to consolidate")

        await maintenance.consolidate(keep.memory_id, [extra.memory_id])

        merged = await service.get(extra.memory_id)
        # Still there, and still traceable: provenance is the only way to
        # answer "why does Bhishma think this?" later.
        assert merged is not None
        assert merged.status is MemoryStatus.superseded

        async with factory() as session:
            row = await MemoryRepository(session).get(extra.memory_id)
            assert row.consolidated_into_memory_id == keep.memory_id
            # A consolidation is not a supersession, and is not recorded as one.
            assert row.supersedes_memory_id is None

    async def test_consolidation_keeps_the_strongest_confidence(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)

        keep = await service.remember(
            MemoryCandidate(
                content="User prefers practical examples.",
                category=MemoryCategory.preference,
                source=MemorySource.automatic_extraction,
                confidence=0.6,
            )
        )
        other = await service.remember(
            MemoryCandidate(
                content="User strongly prefers worked code samples.",
                category=MemoryCategory.preference,
                source=MemorySource.explicit_user,
                confidence=0.95,
            )
        )
        if other.action is not MemoryAction.add:
            pytest.skip("deduplication already merged these")

        await maintenance.consolidate(keep.memory_id, [other.memory_id])
        survivor = await service.get(keep.memory_id)
        # Three statements of one fact are better evidence than one.
        assert survivor.confidence >= 0.95

    async def test_consolidating_nothing_does_nothing(self, factory) -> None:
        maintenance = MemoryMaintenanceService(factory)
        assert await maintenance.consolidate(uuid.uuid4(), []) is None


class TestHealth:
    async def test_reports_counts_without_any_provider_request(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)

        await _remember(service, "User enjoys hiking.", MemoryCategory.interest)
        await _remember(service, "User is building Bhishma.", MemoryCategory.project)
        calls_before = fake_embeddings.provider.calls

        health = await maintenance.health()

        assert health.total == 2
        assert health.by_status["active"] == 2
        assert health.embedded == 2
        assert health.stale_or_missing == 0
        # A status report must not itself cost anything.
        assert fake_embeddings.provider.calls == calls_before

    async def test_renders_without_leaking_content(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)
        await _remember(service, "User has a secret passphrase.", MemoryCategory.personal)

        rendered = (await maintenance.health()).render()
        assert "secret passphrase" not in rendered
        assert "Total memories: 1" in rendered

    async def test_counts_every_status(self, factory) -> None:
        service = MemoryService(factory)
        maintenance = MemoryMaintenanceService(factory)

        keep = await _remember(service, "User enjoys hiking.", MemoryCategory.interest)
        gone = await _remember(service, "User enjoys sailing.", MemoryCategory.interest)
        await service.forget(gone.memory_id)
        await maintenance.archive(keep.memory_id)

        health = await maintenance.health()
        assert health.by_status.get("archived") == 1
        assert health.by_status.get("inactive") == 1


class TestBackfill:
    """Backfill exists for memories written before embeddings did.

    Every fixture here is created through a service with no embedding support,
    which is exactly what a Phase 4-7 database contains: real memories with no
    vectors at all.
    """

    @staticmethod
    async def _seed_unembedded(factory, topics: list[str]) -> None:
        legacy = MemoryService(factory, embeddings=None)
        for topic in topics:
            await legacy.remember(
                MemoryCandidate(
                    content=f"User enjoys {topic}.",
                    category=MemoryCategory.interest,
                    source=MemorySource.explicit_user,
                )
            )

    async def test_embeds_memories_that_have_no_vector(
        self, factory, fake_embeddings
    ) -> None:
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings, batch_size=2)
        await self._seed_unembedded(
            factory, ["hiking", "sailing", "chess", "photography", "gardening"]
        )

        report = await maintenance.backfill_embeddings()
        assert report.embedded == 5
        assert report.skipped == 0
        # Batched: five memories in batches of two is three requests.
        assert report.batches == 3

    async def test_already_embedded_memories_are_skipped(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)
        # Written through an embedding-aware service, so it is embedded on write.
        await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        report = await maintenance.backfill_embeddings()
        assert report.embedded == 0
        assert report.skipped == 1
        assert report.batches == 0

    async def test_a_write_embeds_without_being_asked(
        self, factory, fake_embeddings
    ) -> None:
        """The gap that made backfill look mandatory for new memories too."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        decision = await service.remember(
            MemoryCandidate(
                content="User enjoys hiking.",
                category=MemoryCategory.interest,
                source=MemorySource.explicit_user,
            )
        )

        async with factory() as session:
            vectors = await fake_embeddings.load_vectors(session, [decision.memory_id])
        assert decision.memory_id in vectors

    async def test_a_second_run_does_nothing(self, factory, fake_embeddings) -> None:
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)
        await self._seed_unembedded(factory, ["hiking"])

        first = await maintenance.backfill_embeddings()
        second = await maintenance.backfill_embeddings()
        assert first.embedded == 1
        assert second.embedded == 0

    async def test_stale_content_is_re_embedded(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)
        decision = await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        # Edited through a service with no embeddings, so the stored vector is
        # left describing the old wording.
        legacy = MemoryService(factory, embeddings=None)
        await legacy.update(decision.memory_id, content="User enjoys mountaineering.")

        report = await maintenance.backfill_embeddings()
        assert report.embedded == 1

    async def test_force_re_embeds_everything(self, factory, fake_embeddings) -> None:
        """The path for changing embedding model."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)
        await _remember(service, "User enjoys hiking.", MemoryCategory.interest)

        report = await maintenance.backfill_embeddings(force=True)
        assert report.embedded == 1

    async def test_inactive_memories_are_skipped_by_default(
        self, factory, fake_embeddings
    ) -> None:
        legacy = MemoryService(factory, embeddings=None)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)
        decision = await legacy.remember(
            MemoryCandidate(
                content="User enjoys hiking.",
                category=MemoryCategory.interest,
                source=MemorySource.explicit_user,
            )
        )
        await legacy.forget(decision.memory_id)

        assert (await maintenance.backfill_embeddings()).processed == 0
        assert (await maintenance.backfill_embeddings(include_inactive=True)).embedded == 1

    async def test_a_failure_partway_is_resumable(self, factory) -> None:
        """An interrupted run must not lose the work it already did."""
        from app.exceptions import NetworkError
        from app.memory.embeddings.provider import EmbeddingModelInfo, FakeEmbeddingProvider
        from app.memory.embeddings.service import EmbeddingService

        real = FakeEmbeddingProvider()

        class _FailsAfterFirstBatch:
            def __init__(self) -> None:
                self.info = EmbeddingModelInfo("fake", "fake-embedding-001", 64, 0.0, 1.0)
                self.batches = 0

            async def embed(self, texts):
                self.batches += 1
                if self.batches > 1:
                    raise NetworkError("provider went away")
                return await real.embed(texts)

        await self._seed_unembedded(
            factory, ["hiking", "sailing", "chess", "photography", "gardening", "cycling"]
        )

        embeddings = EmbeddingService(_FailsAfterFirstBatch(), batch_size=2)
        maintenance = MemoryMaintenanceService(factory, embeddings=embeddings, batch_size=2)

        report = await maintenance.backfill_embeddings()
        assert report.embedded == 2
        assert report.failed > 0
        assert report.errors

        # Resuming with a working provider finishes the remaining four; what
        # was already stored is not redone.
        working = EmbeddingService(FakeEmbeddingProvider(), batch_size=2)
        resumed = MemoryMaintenanceService(factory, embeddings=working, batch_size=2)
        second = await resumed.backfill_embeddings()
        assert second.embedded == 4
        assert second.skipped == 2

    async def test_disabled_provider_reports_rather_than_failing(self, factory) -> None:
        from app.memory.embeddings.provider import NullEmbeddingProvider
        from app.memory.embeddings.service import EmbeddingService

        maintenance = MemoryMaintenanceService(
            factory, embeddings=EmbeddingService(NullEmbeddingProvider())
        )
        report = await maintenance.backfill_embeddings()
        assert report.embedded == 0
        assert report.errors


class TestDuplicateCandidates:
    async def test_finds_a_paraphrase_pair(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)

        # Written directly through the repository so deduplication on write
        # does not merge them before maintenance can see them.
        async with factory() as session:
            repo = MemoryRepository(session)
            await repo.create(
                content="User prefers practical examples.",
                category=MemoryCategory.preference,
                source=MemorySource.explicit_user,
                importance=0.5,
                confidence=0.8,
            )
            await repo.create(
                content="User prefers hands-on examples.",
                category=MemoryCategory.preference,
                source=MemorySource.explicit_user,
                importance=0.5,
                confidence=0.8,
            )
            await session.commit()

        await maintenance.backfill_embeddings()
        pairs = await maintenance.duplicate_candidates()
        assert len(pairs) == 1
        assert pairs[0].similarity >= 0.82
        assert service is not None

    async def test_contradictions_are_never_proposed(self, factory, fake_embeddings) -> None:
        maintenance = MemoryMaintenanceService(factory, embeddings=fake_embeddings)

        async with factory() as session:
            repo = MemoryRepository(session)
            for content in ("User likes Java.", "User does not like Java."):
                await repo.create(
                    content=content,
                    category=MemoryCategory.preference,
                    source=MemorySource.explicit_user,
                    importance=0.5,
                    confidence=0.8,
                )
            await session.commit()

        await maintenance.backfill_embeddings()
        # These sit closer together than a real duplicate does. The rules,
        # not the distance, keep them apart.
        assert await maintenance.duplicate_candidates() == []

    async def test_nothing_is_proposed_without_embeddings(self, factory) -> None:
        maintenance = MemoryMaintenanceService(factory, embeddings=None)
        assert await maintenance.duplicate_candidates() == []
