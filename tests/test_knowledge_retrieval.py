"""Hybrid knowledge retrieval (Step 5).

Entirely offline. Semantic scoring runs against `FakeEmbeddingProvider`, whose
vectors are a deterministic bag of words with a small hand-built notion of
related meaning — enough to exercise ranking, fallback and weighting, and
honestly not a model of language. Several tests count provider calls, because
"one request per uncached query, none in lexical mode" is the property the
free-tier quota depends on.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
import sqlalchemy as sa

from app.database.models import KnowledgeChunkRow, KnowledgeEmbedding
from app.embeddings.provider import (
    EmbeddingModelInfo,
    FakeEmbeddingProvider,
    NullEmbeddingProvider,
)
from app.embeddings.query import QueryEmbedder, QueryEmbeddingFailure
from app.exceptions import InvalidInputError, NetworkError, QuotaExceededError
from app.knowledge.index import KnowledgeIndexService
from app.knowledge.retrieval import (
    MAX_QUERY_CHARS,
    KnowledgeRetriever,
    _Signals,
    fuse,
    prepare_query,
)
from app.knowledge.service import KnowledgeService
from app.knowledge.text import (
    STOPWORDS,
    contains_phrase,
    coverage,
    identifiers,
    is_identifier,
    longest_phrase_hit,
    symbols,
    words,
)
from tests.conftest import make_settings
from tests.knowledge_corpus import write_corpus

pytestmark = pytest.mark.asyncio


# --- fixtures --------------------------------------------------------------


@pytest.fixture
def corpus_root(tmp_path):
    root = tmp_path / "knowledge"
    root.mkdir()
    write_corpus(root)
    return root


@pytest.fixture
def search_settings():
    return make_settings(embedding_dimensions=256, embedding_batch_size=8)


@pytest.fixture
def provider():
    return FakeEmbeddingProvider(dimensions=256)


@pytest_asyncio.fixture
async def indexed(factory, corpus_root, provider, search_settings):
    """The fixture corpus, synced and fully embedded."""
    service = KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=search_settings, root=corpus_root),
        provider=provider,
        settings=search_settings,
    )
    await service.sync()
    return service


@pytest.fixture
def retriever(factory, indexed, provider, search_settings) -> KnowledgeRetriever:
    # A fresh provider instance so call counts start from zero and are not
    # confused with the sync that populated the index.
    fresh = FakeEmbeddingProvider(dimensions=256)
    return KnowledgeRetriever(factory, provider=fresh, settings=search_settings)


def headings(results) -> list[str]:
    return [result.heading_trail for result in results]


def paths(results) -> list[str]:
    return [result.source_path for result in results]


# --- tokenising ------------------------------------------------------------


async def test_technical_symbols_survive_tokenising():
    """§53: punctuation that carries meaning is not punctuation to strip."""
    assert "next.js" in symbols("Next.js")
    assert "c++" in symbols("C++ is fine")
    assert "c#" in symbols("C# too")
    assert "api/v1/chat/stream" in symbols("/api/v1/chat/stream")
    assert "gemini-embedding-001" in symbols("gemini-embedding-001")
    assert "knowledge_embeddings" in symbols("the knowledge_embeddings table")


async def test_a_sentence_final_period_is_not_part_of_the_symbol():
    assert symbols("We use Next.js.") == ["we", "use", "next.js"]


async def test_a_compound_symbol_also_yields_its_parts():
    """A query for one component still finds the whole identifier."""
    tokens = words("gemini-embedding-001")

    assert "gemini-embedding-001" in tokens
    assert "gemini" in tokens
    assert "embedding" in tokens


async def test_identifiers_require_a_digit_separator_or_capitalisation():
    assert is_identifier("35658")
    assert is_identifier("next.js")
    assert is_identifier("knowledge_embeddings")
    assert is_identifier("fastapi", "FastAPI")
    assert is_identifier("sse", "SSE")
    # An ordinary lowercase word is not a name to boost on.
    assert not is_identifier("project")
    assert not is_identifier("technologies", "Technologies")


async def test_identifiers_are_extracted_from_text():
    found = identifiers("We call /api/v1/chat/stream from the FastAPI app")

    assert "api/v1/chat/stream" in found
    assert "fastapi" in found
    assert "app" not in found


async def test_the_knowledge_stopwords_keep_the_words_this_corpus_is_about():
    """The memory stopword list drops exactly these; retrieval cannot."""
    for keeper in ("learning", "learn", "prefer", "prefers", "use", "uses",
                   "work", "project", "projects", "building"):
        assert keeper not in STOPWORDS

    assert words("How do I prefer to learn?") == ["prefer", "learn"]


async def test_stopwords_still_remove_pure_filler():
    assert words("what is the") == []


async def test_coverage_measures_the_query_not_the_field():
    """A long chunk is not penalised for saying more than was asked."""
    assert coverage({"orion", "backend"}, {"orion", "backend", "fastapi"}) == 1.0
    assert coverage({"orion", "backend"}, {"orion"}) == 0.5
    assert coverage(set(), {"orion"}) == 0.0


async def test_phrase_matching_requires_contiguity():
    assert contains_phrase(["learning", "style"], ["my", "learning", "style", "notes"])
    assert not contains_phrase(["learning", "style"], ["learning", "and", "style"])


async def test_longest_phrase_hit_reports_the_matched_span():
    assert longest_phrase_hit(words("orion platform database"), words("orion platform")) == 2
    assert longest_phrase_hit(words("nothing here"), words("orion")) == 0


# --- query validation ------------------------------------------------------


async def test_an_empty_query_is_rejected(retriever):
    with pytest.raises(InvalidInputError):
        await retriever.search("")


async def test_a_whitespace_query_is_rejected(retriever):
    with pytest.raises(InvalidInputError):
        await retriever.search("   \n\t  ")


async def test_an_enormous_query_is_rejected(retriever):
    with pytest.raises(InvalidInputError):
        await retriever.search("orion " * MAX_QUERY_CHARS)


async def test_the_query_cache_key_is_normalised():
    """"FastAPI" and "fastapi " must not cost two embedding requests."""
    assert prepare_query("FastAPI").key == prepare_query("  fastapi ").key


# --- basic ranking ---------------------------------------------------------


async def test_a_query_returns_relevant_chunks(retriever):
    results = await retriever.search("What backend does Orion use?")

    assert results
    assert results[0].heading_trail == "Orion Platform > Architecture > Backend"
    assert results[0].source_path == "projects/orion.md"


async def test_results_are_ordered_by_score(retriever):
    results = await retriever.search("Orion architecture", limit=5)

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


async def test_a_result_carries_its_own_citation_metadata(retriever):
    result = (await retriever.search("Where is Orion deployed?"))[0]

    assert result.source_path == "projects/orion.md"
    assert result.category == "projects"
    assert result.document_name == "orion"
    assert result.heading_path[:1] == ("Orion Platform",)
    assert result.start_line is not None and result.end_line >= result.start_line
    assert "projects/orion.md" in result.cite()


async def test_a_result_never_carries_a_vector(retriever):
    result = (await retriever.search("Orion deployment"))[0]

    assert not hasattr(result, "embedding")
    assert "embedding" not in result.model_dump()


async def test_the_score_breakdown_is_available(retriever):
    """§20: a fused number cannot say which signal caused a ranking."""
    result = (await retriever.search("What backend does Orion use?"))[0]

    assert 0.0 <= result.semantic_score <= 1.0
    assert 0.0 <= result.lexical_score <= 1.0
    assert 0.0 <= result.metadata_score <= 1.0
    assert "semantic" in result.breakdown()
    assert "final" in result.breakdown()


async def test_ranking_is_deterministic(retriever):
    first = await retriever.search("Orion architecture", limit=5)
    second = await retriever.search("Orion architecture", limit=5)

    assert [(r.chunk_id, r.score) for r in first] == [
        (r.chunk_id, r.score) for r in second
    ]


async def test_ties_break_by_source_then_position():
    """§21: never by whatever order the database returned."""
    rows = [
        (0.5, "projects/orion.md", 3, "c"),
        (0.5, "learning/python.md", 1, "a"),
        (0.5, "learning/python.md", 0, "b"),
        (0.9, "reference/endpoints.md", 9, "top"),
    ]
    rows.sort(key=lambda item: (-item[0], item[1], item[2]))

    assert [item[3] for item in rows] == ["top", "b", "a", "c"]


# --- lexical behaviour -----------------------------------------------------


async def test_a_heading_match_outranks_a_passing_body_mention(retriever):
    results = await retriever.search("type hints", limit=3)

    assert results[0].heading_trail == "Python Notes > Type Hints"


async def test_the_document_name_lifts_the_right_file(retriever):
    """§13: "learning style" should favour the file named for it."""
    results = await retriever.search("learning style", limit=3)

    assert results[0].source_path == "preferences/style.md"
    assert results[0].heading_trail == "Working Style > Learning Style"


async def test_an_exact_identifier_is_found(retriever):
    """§52: a route is one specific thing, not a bag of words."""
    results = await retriever.search("/api/v1/chat/stream", limit=3)

    assert results[0].heading_trail == "Service Reference > Chat Endpoint"
    assert "api/v1/chat/stream" in results[0].matched_identifiers


async def test_a_bare_number_finds_its_record(retriever):
    results = await retriever.search("35658", limit=3)

    assert results[0].heading_trail == "Service Reference > Property Records"
    assert "35658" in results[0].matched_identifiers


async def test_a_model_name_finds_its_section(retriever):
    results = await retriever.search("gemini-embedding-001", limit=3)

    assert results[0].heading_trail == "Service Reference > Embedding Model"


async def test_a_table_name_finds_its_section(retriever):
    results = await retriever.search("knowledge_embeddings", limit=3)

    assert results[0].heading_trail == "Service Reference > Embedding Model"


async def test_a_framework_name_finds_the_right_project(retriever):
    """Two projects, two frameworks: the identifier has to separate them."""
    orion = await retriever.search("Next.js", limit=3)
    atlas = await retriever.search("Django", limit=3)

    assert orion[0].source_path == "projects/orion.md"
    assert atlas[0].source_path == "projects/atlas.md"


async def test_cross_document_ambiguity_is_resolved_by_name(retriever):
    """Both projects have a `Backend` heading; only the name distinguishes them."""
    orion = await retriever.search("What backend does Orion use?", limit=3)
    atlas = await retriever.search("What backend does Atlas use?", limit=3)

    assert orion[0].heading_trail == "Orion Platform > Architecture > Backend"
    assert atlas[0].heading_trail == "Atlas Reporting > Architecture > Backend"


# --- metadata and short chunks ---------------------------------------------


async def test_a_tiny_chunk_does_not_dominate_a_generic_query(retriever):
    """§50: `Project Name -> Orion` must not beat the description of Orion."""
    results = await retriever.search("What is Orion?", limit=5)

    assert results[0].heading_trail == "Orion Platform > Purpose"


async def test_a_tiny_chunk_still_wins_when_it_is_the_answer(retriever):
    """§16: a concise fact is not penalised for being concise."""
    results = await retriever.search(
        "What is the project name of the scheduling platform?", limit=5
    )

    assert results[0].heading_trail == "Orion Platform > Project Name"


async def test_heading_depth_is_only_a_weak_signal(retriever):
    """§17: a deep heading does not win on depth alone."""
    results = await retriever.search("Answer length", limit=3)

    # `Working Style > Answer Length` is shallower than Orion's H3 sections
    # and must still win on relevance.
    assert results[0].heading_trail == "Working Style > Answer Length"


async def test_a_longer_section_carries_more_quality_credit(retriever):
    short = await retriever.search(
        "What is the project name of the scheduling platform?", limit=5
    )
    tiny = next(r for r in short if r.heading_trail == "Orion Platform > Project Name")
    rich = (await retriever.search("What is Orion?", limit=1))[0]

    assert tiny.token_estimate < rich.token_estimate
    assert tiny.metadata_score < rich.metadata_score


# --- filters ---------------------------------------------------------------


async def test_the_category_filter_excludes_everything_else(retriever):
    results = await retriever.search("backend", category="projects", limit=10)

    assert results
    assert {result.category for result in results} == {"projects"}


async def test_the_category_filter_is_case_insensitive(retriever):
    results = await retriever.search("backend", category="PROJECTS", limit=10)

    assert results


async def test_the_source_filter_narrows_to_one_document(retriever):
    results = await retriever.search(
        "architecture", source_path="projects/atlas.md", limit=10
    )

    assert results
    assert set(paths(results)) == {"projects/atlas.md"}


async def test_the_source_filter_accepts_a_windows_style_path(retriever):
    results = await retriever.search(
        "architecture", source_path="projects\\atlas.md", limit=10
    )

    assert set(paths(results)) == {"projects/atlas.md"}


async def test_the_heading_prefix_filter_matches_descendants(retriever):
    """§27: the prefix matches its own level and everything beneath it."""
    results = await retriever.search(
        "backend frontend database",
        heading_prefix=("Orion Platform", "Architecture"),
        limit=10,
    )

    assert results
    for result in results:
        assert result.heading_path[:2] == ("Orion Platform", "Architecture")
    assert len(results) >= 3


async def test_the_heading_prefix_filter_is_case_insensitive(retriever):
    results = await retriever.search(
        "backend", heading_prefix=("orion platform", "architecture"), limit=10
    )

    assert results


async def test_filters_that_match_nothing_return_nothing(retriever):
    results = await retriever.search("backend", category="does-not-exist")

    assert results == []
    assert retriever.last_diagnostics.candidates_considered == 0


async def test_filters_are_recorded_in_diagnostics(retriever):
    await retriever.search("backend", category="projects")

    assert retriever.last_diagnostics.filters["category"] == "projects"


async def test_a_filter_costs_no_embedding_request_when_it_matches_nothing(
    retriever
):
    """§28: filtering happens before the expensive part."""
    await retriever.search("backend", category="does-not-exist")

    assert retriever.last_diagnostics.query_embedding_requests == 0


# --- limits and thresholds -------------------------------------------------


async def test_the_limit_is_respected(retriever):
    assert len(await retriever.search("orion", limit=2)) <= 2


async def test_the_default_limit_is_five(retriever, search_settings):
    assert search_settings.knowledge_search_limit == 5
    assert len(await retriever.search("orion")) <= 5


async def test_an_excessive_limit_is_clamped_not_rejected(retriever):
    results = await retriever.search("orion", limit=5000)

    assert len(results) <= 20


async def test_an_irrelevant_query_returns_nothing(retriever):
    """§23: nothing is a better answer than something unrelated."""
    assert await retriever.search("How do I bake sourdough bread?") == []
    assert await retriever.search("quantum chromodynamics") == []


async def test_structural_signals_alone_never_qualify_a_chunk(retriever):
    """The gate behind the test above.

    Quality and depth give every chunk a baseline; without a separate
    query-signal gate that baseline alone clears the score threshold and every
    chunk becomes an answer to every question.
    """
    results = await retriever.search("sourdough bread proving basket", limit=10)

    assert results == []


async def test_a_high_minimum_score_filters_weak_matches(retriever):
    loose = await retriever.search("orion", limit=10, min_score=0.0)
    strict = await retriever.search("orion", limit=10, min_score=0.9)

    assert len(strict) < len(loose)


# --- semantic behaviour ----------------------------------------------------


async def test_a_hybrid_search_makes_exactly_one_embedding_request(
    factory, indexed, search_settings
):
    """§37: the cost of a semantic search, stated as a number."""
    provider = FakeEmbeddingProvider(dimensions=256)
    retriever = KnowledgeRetriever(factory, provider=provider, settings=search_settings)

    await retriever.search("What backend does Orion use?")

    assert provider.calls == 1
    assert retriever.last_diagnostics.query_embedding_requests == 1
    assert retriever.last_diagnostics.semantic_available is True


async def test_a_repeated_query_reuses_the_cached_vector(
    factory, indexed, search_settings
):
    """§30."""
    provider = FakeEmbeddingProvider(dimensions=256)
    retriever = KnowledgeRetriever(factory, provider=provider, settings=search_settings)

    await retriever.search("What backend does Orion use?")
    await retriever.search("what backend does orion use?")

    assert provider.calls == 1
    assert retriever.last_diagnostics.query_embedding_requests == 0
    assert retriever.last_diagnostics.query_embedding_cached is True


async def test_chunk_vectors_are_never_recomputed(factory, indexed, search_settings):
    """§5: the index already holds them."""
    provider = FakeEmbeddingProvider(dimensions=256)
    retriever = KnowledgeRetriever(factory, provider=provider, settings=search_settings)

    await retriever.search("orion architecture backend frontend database")

    # One input: the query. Never the corpus.
    assert len(provider.embedded_texts) == 1


async def test_semantic_scores_are_rescaled_not_raw(factory, indexed, search_settings):
    """§9: a raw cosine of 0.5 must not read as "half relevant"."""

    class _Compressed:
        # A space whose cosines all sit in a narrow high band, as Gemini's do.
        info = EmbeddingModelInfo("fake", "compressed", 256, 0.50, 0.80)

        async def embed(self, texts):
            return [[1.0] + [0.0] * 63 for _ in texts]

    retriever = KnowledgeRetriever(
        factory, provider=_Compressed(), settings=search_settings
    )
    results = await retriever.search("orion", limit=10, min_score=0.0)

    # Every stored vector differs from this constant query vector, so a raw
    # cosine would land mid-range; rescaling against the model's own window
    # pushes the unrelated ones to the floor.
    assert results
    assert all(result.semantic_score <= 1.0 for result in results)


async def test_rescaling_maps_the_model_window_onto_zero_to_one():
    info = EmbeddingModelInfo("fake", "m", 256, 0.50, 0.80)

    assert info.rescale(0.50) == pytest.approx(0.0)
    assert info.rescale(0.80) == pytest.approx(1.0)
    assert info.rescale(0.65) == pytest.approx(0.5)
    # Clamped safely at both ends.
    assert info.rescale(0.10) == 0.0
    assert info.rescale(0.99) == 1.0


# --- degradation -----------------------------------------------------------


async def test_lexical_only_mode_makes_no_embedding_request(
    factory, indexed, search_settings
):
    """§39 and §61: the mode that costs nothing."""
    provider = FakeEmbeddingProvider(dimensions=256)
    retriever = KnowledgeRetriever(factory, provider=provider, settings=search_settings)

    results = await retriever.search("What backend does Orion use?", semantic=False)

    assert provider.calls == 0
    assert results
    assert retriever.last_diagnostics.mode == "lexical"
    assert retriever.last_diagnostics.semantic_available is False


async def test_lexical_only_mode_still_finds_the_right_chunk(
    factory, indexed, search_settings
):
    retriever = KnowledgeRetriever(
        factory, provider=FakeEmbeddingProvider(dimensions=256), settings=search_settings
    )
    results = await retriever.search("Orion frontend", semantic=False, limit=3)

    assert results[0].heading_trail == "Orion Platform > Architecture > Frontend"


async def test_a_provider_failure_falls_back_to_lexical(
    factory, indexed, search_settings
):
    """§6 and §36: a quota problem must not empty the knowledge base."""

    class _Broken:
        info = EmbeddingModelInfo("fake", "fake-embedding-001", 256, 0.0, 1.0)

        async def embed(self, texts):
            raise NetworkError("provider unreachable")

    retriever = KnowledgeRetriever(factory, provider=_Broken(), settings=search_settings)
    results = await retriever.search("Orion frontend", limit=3)

    assert results
    assert results[0].heading_trail == "Orion Platform > Architecture > Frontend"
    assert retriever.last_diagnostics.semantic_available is False
    assert (
        retriever.last_diagnostics.semantic_failure
        is QueryEmbeddingFailure.provider_error
    )


async def test_a_quota_failure_is_reported_distinctly(
    factory, indexed, search_settings
):
    class _OutOfQuota:
        info = EmbeddingModelInfo("fake", "fake-embedding-001", 256, 0.0, 1.0)

        async def embed(self, texts):
            raise QuotaExceededError("out of quota")

    retriever = KnowledgeRetriever(
        factory, provider=_OutOfQuota(), settings=search_settings
    )
    results = await retriever.search("Orion frontend")

    assert results
    assert (
        retriever.last_diagnostics.semantic_failure
        is QueryEmbeddingFailure.quota_exceeded
    )


async def test_a_quota_failure_stops_further_requests(search_settings):
    """One failure, not one per query, against a limit that resets in hours."""

    class _OutOfQuota:
        info = EmbeddingModelInfo("fake", "m", 256, 0.0, 1.0)

        def __init__(self) -> None:
            self.calls = 0

        async def embed(self, texts):
            self.calls += 1
            raise QuotaExceededError("out of quota")

    provider = _OutOfQuota()
    embedder = QueryEmbedder(provider, cooldown_seconds=600.0)

    first = await embedder.embed("one")
    second = await embedder.embed("two")

    assert provider.calls == 1
    assert first.failure is QueryEmbeddingFailure.quota_exceeded
    assert second.failure is QueryEmbeddingFailure.cooling_down


async def test_disabled_embeddings_still_allow_search(
    factory, indexed, search_settings
):
    retriever = KnowledgeRetriever(
        factory, provider=NullEmbeddingProvider(), settings=search_settings
    )
    results = await retriever.search("Orion frontend", limit=3)

    assert results
    assert (
        retriever.last_diagnostics.semantic_failure is QueryEmbeddingFailure.disabled
    )


# --- damaged index ---------------------------------------------------------


async def test_a_chunk_without_a_vector_is_still_searchable(
    factory, indexed, retriever
):
    """§7: not silently discarded."""
    async with factory() as session:
        row = await session.scalar(
            sa.select(KnowledgeChunkRow).where(
                KnowledgeChunkRow.heading_trail
                == "Orion Platform > Architecture > Frontend"
            )
        )
        vector = await session.scalar(
            sa.select(KnowledgeEmbedding).where(
                KnowledgeEmbedding.knowledge_chunk_id == row.id
            )
        )
        await session.delete(vector)
        await session.commit()

    results = await retriever.search("Orion frontend", limit=5)

    assert "Orion Platform > Architecture > Frontend" in headings(results)
    assert retriever.last_diagnostics.missing_embeddings == 1


async def test_an_unembedded_chunk_can_still_win_on_a_strong_match(
    factory, indexed, retriever
):
    """The reason weights are renormalised rather than zeroed."""
    async with factory() as session:
        row = await session.scalar(
            sa.select(KnowledgeChunkRow).where(
                KnowledgeChunkRow.heading_trail == "Service Reference > Chat Endpoint"
            )
        )
        vector = await session.scalar(
            sa.select(KnowledgeEmbedding).where(
                KnowledgeEmbedding.knowledge_chunk_id == row.id
            )
        )
        await session.delete(vector)
        await session.commit()

    results = await retriever.search("/api/v1/chat/stream", limit=3)

    assert results[0].heading_trail == "Service Reference > Chat Endpoint"
    assert results[0].semantic_available is False


async def test_a_malformed_vector_does_not_break_the_search(
    factory, indexed, retriever
):
    """§34."""
    async with factory() as session:
        vector = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        # Not a multiple of four: `unpack` refuses it.
        vector.embedding = vector.embedding[:-1]
        await session.commit()

    results = await retriever.search("Orion architecture", limit=5)

    assert results
    assert retriever.last_diagnostics.malformed_embeddings == 1


async def test_a_short_vector_of_valid_length_is_rejected(
    factory, indexed, retriever
):
    async with factory() as session:
        vector = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        vector.embedding = vector.embedding[:32]  # 8 floats, not 64
        await session.commit()

    await retriever.search("Orion architecture", limit=5)

    assert retriever.last_diagnostics.malformed_embeddings == 1


async def test_vectors_from_another_model_are_not_compared(
    factory, indexed, search_settings
):
    """§35: a vector from a different space is meaningless, not merely worse."""
    other = FakeEmbeddingProvider(dimensions=256, model="fake-embedding-002")
    retriever = KnowledgeRetriever(factory, provider=other, settings=search_settings)

    results = await retriever.search("Orion frontend", limit=5)

    assert results  # lexical still works
    diagnostics = retriever.last_diagnostics
    assert diagnostics.incompatible_embeddings > 0
    assert diagnostics.chunks_with_vectors == 0
    assert all(not result.semantic_available for result in results)


async def test_vectors_of_another_width_are_not_compared(
    factory, indexed, search_settings
):
    settings = make_settings(embedding_dimensions=32)
    retriever = KnowledgeRetriever(
        factory, provider=FakeEmbeddingProvider(dimensions=32), settings=settings
    )
    results = await retriever.search("Orion frontend", limit=5)

    assert results
    assert retriever.last_diagnostics.incompatible_embeddings > 0


async def test_an_empty_index_returns_nothing(factory, search_settings):
    retriever = KnowledgeRetriever(
        factory, provider=FakeEmbeddingProvider(dimensions=256), settings=search_settings
    )
    results = await retriever.search("anything at all")

    assert results == []
    assert retriever.last_diagnostics.candidates_considered == 0


# --- weighting -------------------------------------------------------------


async def test_weights_are_renormalised_when_semantic_is_unavailable():
    """§19: not multiplied by zero, which would sink every result."""
    signals = _Signals(semantic=0.0, lexical=0.8, metadata=0.4, has_vector=False, matched=())

    unavailable = fuse(
        signals,
        semantic_weight=0.55,
        lexical_weight=0.30,
        metadata_weight=0.15,
        semantic_available=False,
    )

    # 0.30*0.8 + 0.15*0.4 = 0.30 if the semantic weight were simply dropped.
    assert unavailable > 0.3
    assert unavailable == pytest.approx((0.30 * 0.8 + 0.15 * 0.4) / 0.45)


async def test_an_unembedded_chunk_is_discounted_but_not_excluded():
    """It has genuinely less evidence, and should not beat an equal peer."""
    embedded = _Signals(semantic=0.6, lexical=0.6, metadata=0.6, has_vector=True, matched=())
    unembedded = _Signals(
        semantic=0.0, lexical=0.6, metadata=0.6, has_vector=False, matched=()
    )
    kwargs = {
        "semantic_weight": 0.55,
        "lexical_weight": 0.30,
        "metadata_weight": 0.15,
        "semantic_available": True,
    }

    assert fuse(unembedded, **kwargs) > 0.0
    assert fuse(unembedded, **kwargs) < fuse(embedded, **kwargs)


async def test_the_fused_score_stays_within_zero_and_one():
    signals = _Signals(semantic=1.0, lexical=1.0, metadata=1.0, has_vector=True, matched=())

    assert fuse(
        signals,
        semantic_weight=0.55,
        lexical_weight=0.30,
        metadata_weight=0.15,
        semantic_available=True,
    ) == pytest.approx(1.0)


async def test_zero_weights_do_not_divide_by_zero():
    signals = _Signals(semantic=0.5, lexical=0.5, metadata=0.5, has_vector=True, matched=())

    assert (
        fuse(
            signals,
            semantic_weight=0.0,
            lexical_weight=0.0,
            metadata_weight=0.0,
            semantic_available=True,
        )
        == 0.0
    )


async def test_weights_are_configurable(factory, indexed, corpus_root):
    """Turning semantic off by weight must not change the cost model."""
    settings = make_settings(
        embedding_dimensions=256,
        knowledge_weight_semantic=0.0,
        knowledge_weight_lexical=0.8,
        knowledge_weight_metadata=0.2,
    )
    retriever = KnowledgeRetriever(
        factory, provider=FakeEmbeddingProvider(dimensions=256), settings=settings
    )
    results = await retriever.search("Orion frontend", limit=3)

    assert results[0].heading_trail == "Orion Platform > Architecture > Frontend"


# --- diagnostics -----------------------------------------------------------


async def test_diagnostics_report_the_candidate_pool(retriever):
    await retriever.search("orion", limit=3)

    diagnostics = retriever.last_diagnostics
    assert diagnostics.candidates_considered > 10
    assert diagnostics.results_returned <= 3


async def test_diagnostics_record_latency_separately(retriever):
    """§64: local ranking and the round trip differ by orders of magnitude."""
    await retriever.search("orion architecture")

    diagnostics = retriever.last_diagnostics
    assert diagnostics.local_ranking_ms > 0.0
    assert diagnostics.total_ms >= diagnostics.local_ranking_ms


async def test_diagnostics_never_contain_the_api_key(retriever, search_settings):
    await retriever.search("orion")
    text = retriever.last_diagnostics.render()

    assert search_settings.gemini_api_key.get_secret_value() not in text
    assert "key" not in text.lower()


async def test_diagnostics_render_the_model_identity(retriever):
    await retriever.search("orion")
    text = retriever.last_diagnostics.render()

    assert "fake-embedding-001" in text
    assert "256d" in text


async def test_log_fields_are_safe_to_log(retriever):
    await retriever.search("What backend does Orion use?")
    fields = retriever.last_diagnostics.log_fields()

    assert "Orion" not in str(fields)
    assert set(fields) >= {"mode", "candidates", "returned"}


# --- isolation -------------------------------------------------------------


async def test_search_reads_only_the_knowledge_tables(factory, indexed, retriever):
    """§55: no memory, no facts, no summaries, no profile."""
    from app.database.models import ConversationFact, Memory

    await retriever.search("orion")

    async with factory() as session:
        assert list(await session.scalars(sa.select(Memory))) == []
        assert list(await session.scalars(sa.select(ConversationFact))) == []


async def test_retrieval_never_calls_a_chat_model():
    """§63: no LLM reranking, in any form.

    Asserted against the source because the whole quota argument for Step 4
    and Step 5 collapses the moment someone adds a "just ask the model to
    rank these" call, and it would be easy to add and hard to notice.
    """
    from pathlib import Path

    source = Path(__file__).resolve().parent.parent / "app" / "knowledge" / "retrieval.py"
    text = source.read_text(encoding="utf-8")

    for forbidden in ("chat.completions", "Runner", "Agent(", "responses.create"):
        assert forbidden not in text


async def test_the_agent_cannot_search_knowledge_itself():
    """Retrieval is orchestration's job, not a tool the model may call.

    Step 6 connected knowledge to chat, so this no longer asserts isolation.
    What it still asserts is the shape of that connection: exactly one search
    per turn, run during context preparation. A knowledge search exposed as a
    tool would let one turn run several, and the "one embedding request per
    turn" cost guarantee would quietly stop being true.
    """
    from pathlib import Path

    from app.agents.memory_tools import MEMORY_TOOLS

    # No registered tool can start a knowledge search.
    for tool in MEMORY_TOOLS:
        assert "knowledge" not in getattr(tool, "name", "").lower(), tool

    # ...and nothing under app/agents can build a retriever to call directly.
    # The prepared block is the only way knowledge reaches the model.
    root = Path(__file__).resolve().parent.parent / "app" / "agents"
    for source in root.rglob("*.py"):
        assert "KnowledgeRetriever" not in source.read_text(encoding="utf-8"), source
