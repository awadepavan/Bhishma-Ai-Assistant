"""Hybrid retrieval, and the evaluation corpus that guards it.

The corpus is small and fixed on purpose. It is not a benchmark; it is a
regression net, so that a future change to weights or thresholds cannot
quietly make retrieval worse in the exact ways this phase set out to fix.

All of it runs on the deterministic fake provider, so the numbers below mean
"the fusion logic behaves", not "the embedding model understands English".
Whether the real model understands the paraphrase is a live-verification
question, and is checked there instead.
"""

from __future__ import annotations

import pytest

from app.memory.embeddings.service import EmbeddingService
from app.memory.hybrid import (
    HYBRID_MIN_RELEVANCE,
    HybridMemoryRetriever,
    exact_term_overlap,
    fuse_score,
)
from app.memory.repository import MemoryRepository
from app.memory.schemas import (
    MemoryCandidate,
    MemoryCategory,
    MemorySource,
    MemoryStatus,
)
from app.memory.service import MemoryService

# The corpus from the phase specification, with the category each fact would
# naturally be stored under.
CORPUS: list[tuple[str, MemoryCategory]] = [
    ("User prefers practical examples.", MemoryCategory.preference),
    ("User is learning FastAPI.", MemoryCategory.learning),
    ("User works as a Web Developer.", MemoryCategory.career),
    ("User is building Bhishma.", MemoryCategory.project),
    ("User enjoys hiking.", MemoryCategory.interest),
    ("User wants concise explanations.", MemoryCategory.preference),
]


async def _seed(service: MemoryService, corpus=CORPUS) -> dict[str, object]:
    stored: dict[str, object] = {}
    for content, category in corpus:
        decision = await service.remember(
            MemoryCandidate(
                content=content, category=category, source=MemorySource.explicit_user
            )
        )
        stored[content] = decision.memory_id
        if service.embeddings is not None:
            await service.sync_embedding(decision.memory_id)
    return stored


def _contents(results) -> list[str]:
    return [item.memory.content for item in results]


class TestEvaluationCorpus:
    """Top-1 accuracy on the specification's own query set."""

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("What framework am I currently studying?", "User is learning FastAPI."),
            ("What AI assistant am I building?", "User is building Bhishma."),
            ("What outdoor activities do I enjoy?", "User enjoys hiking."),
        ],
    )
    async def test_top_result_is_correct(
        self, factory, fake_embeddings, query: str, expected: str
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(service)

        results = await service.search(query, limit=3)
        assert results, f"no memories retrieved for {query!r}"
        assert results[0].content == expected

    async def test_recall_at_three_across_the_corpus(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(service)

        cases = [
            ("What framework am I currently studying?", "User is learning FastAPI."),
            ("What AI assistant am I building?", "User is building Bhishma."),
            ("What outdoor activities do I enjoy?", "User enjoys hiking."),
            ("What do I do for work?", "User works as a Web Developer."),
        ]
        hits = 0
        for query, expected in cases:
            results = await service.search(query, limit=3)
            if expected in [item.content for item in results]:
                hits += 1
        assert hits == len(cases), "every query should find its memory in the top 3"

    async def test_irrelevant_memories_are_not_injected(
        self, factory, fake_embeddings
    ) -> None:
        """The Phase 4 failure this must not regress into."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(service)

        results = await service._search_scored(
            "What is 2 + 2?", limit=5, require_text_match=True
        )
        assert "User enjoys hiking." not in _contents(results)


class TestExactMatch:
    async def test_a_named_project_wins(self, factory, fake_embeddings) -> None:
        """Names must survive whatever the vectors do."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(service)

        results = await service.search("What do you remember about Bhishma?", limit=3)
        assert results[0].content == "User is building Bhishma."

    async def test_exact_overlap_detects_shared_names(self) -> None:
        assert exact_term_overlap(
            "What do you remember about Bhishma?", "User is building Bhishma."
        )

    async def test_exact_overlap_ignores_ordinary_words(self) -> None:
        # Otherwise every memory containing "building" would count as exact.
        assert not exact_term_overlap(
            "what am I building?", "User is building something."
        )

    async def test_a_framework_name_is_found(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(service)

        results = await service.search("Tell me about FastAPI", limit=3)
        assert results[0].content == "User is learning FastAPI."


class TestStatusFiltering:
    async def test_superseded_memories_are_never_retrieved(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        stored = await _seed(service)

        await service.correct(
            stored["User works as a Web Developer."],
            content="User works as an AI Engineer.",
        )
        results = await service.search("What do I do for work?", limit=5)
        contents = [item.content for item in results]

        assert "User works as an AI Engineer." in contents
        # History must not leak into an answer about the present.
        assert "User works as a Web Developer." not in contents

    async def test_archived_memories_are_never_retrieved(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        stored = await _seed(service)

        async with factory() as session:
            repo = MemoryRepository(session)
            await repo.set_status(stored["User enjoys hiking."], MemoryStatus.archived)
            await session.commit()

        results = await service.search("What outdoor activities do I enjoy?", limit=5)
        assert "User enjoys hiking." not in [item.content for item in results]

    async def test_inactive_memories_are_never_retrieved(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        stored = await _seed(service)
        await service.forget(stored["User enjoys hiking."])

        results = await service.search("hiking", limit=5)
        assert "User enjoys hiking." not in [item.content for item in results]

    async def test_history_is_available_through_a_separate_path(
        self, factory, fake_embeddings
    ) -> None:
        """Inspecting history must not require contaminating retrieval."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        stored = await _seed(service)
        await service.correct(
            stored["User works as a Web Developer."],
            content="User works as an AI Engineer.",
        )

        history = await service.list_with_history(status=MemoryStatus.superseded)
        assert len(history) == 1
        view, replaced_by, _ = history[0]
        assert view.content == "User works as a Web Developer."
        assert replaced_by == "User works as an AI Engineer."


class TestFallback:
    async def test_works_with_no_embedding_service_at_all(self, factory) -> None:
        service = MemoryService(factory, embeddings=None)
        await _seed(service)

        results = await service.search("hiking", limit=3)
        assert "User enjoys hiking." in [item.content for item in results]

    async def test_works_when_the_provider_fails(self, factory, failing_embeddings) -> None:
        service = MemoryService(factory, embeddings=failing_embeddings)
        await _seed(service)

        # Lexical retrieval still answers, so a broken provider degrades the
        # quality of retrieval rather than removing it.
        results = await service.search("hiking", limit=3)
        assert "User enjoys hiking." in [item.content for item in results]
        assert failing_embeddings.diagnostics.embedding_failures > 0

    async def test_memories_without_vectors_are_still_retrievable(
        self, factory, fake_embeddings
    ) -> None:
        """A partial backfill must not be worse than no backfill."""
        service = MemoryService(factory, embeddings=fake_embeddings)

        # Seeded without ever calling sync_embedding: no vectors exist.
        for content, category in CORPUS:
            await service.remember(
                MemoryCandidate(
                    content=content, category=category, source=MemorySource.explicit_user
                )
            )

        results = await service.search("hiking", limit=3)
        assert "User enjoys hiking." in [item.content for item in results]

    async def test_mixed_embedded_and_unembedded_both_rank(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        stored = await _seed(service, corpus=CORPUS[:3])
        # Add one more without embedding it.
        await service.remember(
            MemoryCandidate(
                content="User enjoys hiking.",
                category=MemoryCategory.interest,
                source=MemorySource.explicit_user,
            )
        )
        assert stored

        results = await service.search("hiking", limit=5)
        assert "User enjoys hiking." in [item.content for item in results]


class TestScoring:
    def _memory(self, factory=None):
        from app.database.models import Memory

        return Memory(
            content="User prefers practical examples.",
            normalized_content="user prefers practical examples",
            category="preference",
            source="explicit_user",
            status="active",
            importance=0.5,
            confidence=0.7,
            access_count=0,
        )

    def test_score_stays_within_zero_and_one(self) -> None:
        score = fuse_score(
            self._memory(),
            semantic=1.0,
            lexical=1.0,
            category=MemoryCategory.preference,
            exact=True,
            semantic_available=True,
        )
        assert 0.0 <= score <= 1.0

    def test_semantic_weight_is_redistributed_when_unavailable(self) -> None:
        """Otherwise every memory sinks below the threshold together."""
        memory = self._memory()
        with_semantic = fuse_score(
            memory,
            semantic=0.0,
            lexical=0.9,
            category=None,
            exact=False,
            semantic_available=True,
        )
        without_semantic = fuse_score(
            memory,
            semantic=0.0,
            lexical=0.9,
            category=None,
            exact=False,
            semantic_available=False,
        )
        assert without_semantic > with_semantic
        assert without_semantic >= HYBRID_MIN_RELEVANCE

    def test_exact_match_lifts_the_score(self) -> None:
        memory = self._memory()
        base = fuse_score(
            memory,
            semantic=0.3,
            lexical=0.0,
            category=None,
            exact=False,
            semantic_available=True,
        )
        boosted = fuse_score(
            memory,
            semantic=0.3,
            lexical=0.0,
            category=None,
            exact=True,
            semantic_available=True,
        )
        assert boosted > base

    def test_a_matching_category_lifts_the_score(self) -> None:
        memory = self._memory()
        without = fuse_score(
            memory,
            semantic=0.2,
            lexical=0.2,
            category=None,
            exact=False,
            semantic_available=True,
        )
        with_category = fuse_score(
            memory,
            semantic=0.2,
            lexical=0.2,
            category=MemoryCategory.preference,
            exact=False,
            semantic_available=True,
        )
        assert with_category > without


class TestDiagnostics:
    async def test_stats_report_counts_only(self, factory, fake_embeddings) -> None:
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(service)
        await service.search("What am I building?", limit=3)

        stats = service.last_retrieval_stats
        assert stats is not None
        assert stats.mode == "hybrid"
        assert stats.merged_candidates == len(CORPUS)

        fields = stats.as_log_fields()
        # Counts and a mode name. Never content, never a vector.
        assert set(fields) == {
            "retrieval_mode",
            "semantic_candidates",
            "lexical_candidates",
            "merged_candidates",
            "memories_returned",
            "retrieval_fell_back",
        }
        assert all(isinstance(value, (int, str, bool)) for value in fields.values())

    async def test_mode_reports_lexical_when_embeddings_fail(
        self, factory, failing_embeddings
    ) -> None:
        service = MemoryService(factory, embeddings=failing_embeddings)
        await _seed(service)
        await service.search("hiking", limit=3)

        assert service.last_retrieval_stats.mode == "lexical"
        assert service.last_retrieval_stats.fell_back is True


class TestRetrieverProtocol:
    async def test_hybrid_satisfies_the_existing_protocol(
        self, factory, fake_embeddings
    ) -> None:
        """Phase 4's abstraction still holds, so no consumer changed."""
        from app.memory.retrieval import MemoryRetriever

        async with factory() as session:
            retriever = HybridMemoryRetriever(
                MemoryRepository(session), session=session, embeddings=fake_embeddings
            )
            assert isinstance(retriever, MemoryRetriever)

    async def test_lexical_mode_uses_the_keyword_retriever(
        self, factory, fake_embeddings
    ) -> None:
        service = MemoryService(
            factory, embeddings=fake_embeddings, retrieval_mode="lexical"
        )
        await _seed(service)
        await service.search("hiking", limit=3)

        # KeywordRetriever exposes no stats, so configuration really took effect.
        assert service.last_retrieval_stats is None


def test_embedding_service_reports_availability() -> None:
    from app.memory.embeddings.provider import FakeEmbeddingProvider

    service = EmbeddingService(FakeEmbeddingProvider())
    assert service.enabled and service.available


class TestHybridBeatsLexical:
    """The comparison this phase exists to make."""

    async def test_paraphrase_is_found_only_by_hybrid(
        self, factory, fake_embeddings
    ) -> None:
        # Deliberately not a preference: those get a relevance floor for being
        # about how to answer, which would hide the difference being measured.
        corpus = [
            ("User is studying FastAPI.", MemoryCategory.learning),
            ("User is building Bhishma.", MemoryCategory.project),
            ("User enjoys hiking.", MemoryCategory.interest),
        ]

        hybrid = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(hybrid, corpus)

        # No content word is shared between the query and the memory.
        query = "Which framework am I learning?"

        lexical_service = MemoryService(
            factory, embeddings=fake_embeddings, retrieval_mode="lexical"
        )
        lexical = await lexical_service._search_scored(
            query, limit=3, require_text_match=True
        )
        semantic = await hybrid._search_scored(query, limit=3, require_text_match=True)

        target = "User is studying FastAPI."
        assert target not in _contents(lexical), (
            "lexical retrieval should miss this paraphrase; if it does not, "
            "the test no longer demonstrates anything"
        )
        assert target in _contents(semantic)


class TestSemanticFalsePositives:
    async def test_similarity_does_not_invent_an_answer(
        self, factory, fake_embeddings
    ) -> None:
        """Ranking may be wrong; it must not fabricate support."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(
            service,
            [
                ("User likes Python.", MemoryCategory.preference),
                ("User is learning FastAPI.", MemoryCategory.learning),
                ("User uses Java at work.", MemoryCategory.career),
            ],
        )

        results = await service.search("What programming language am I learning?", limit=3)
        contents = [item.content for item in results]

        # Every returned memory is one that was actually stored: retrieval
        # surfaces facts, it never synthesises them.
        assert set(contents) <= {
            "User likes Python.",
            "User is learning FastAPI.",
            "User uses Java at work.",
        }

    async def test_an_unrelated_preference_is_not_injected(
        self, factory, fake_embeddings
    ) -> None:
        """Phase 5's over-personalisation guard, under semantic retrieval."""
        service = MemoryService(factory, embeddings=fake_embeddings)
        await _seed(
            service,
            [
                ("User prefers spicy food.", MemoryCategory.preference),
                ("User is learning FastAPI.", MemoryCategory.learning),
            ],
        )

        results = await service._search_scored(
            "Explain Python decorators.", limit=3, require_text_match=True
        )
        assert "User prefers spicy food." not in _contents(results)
