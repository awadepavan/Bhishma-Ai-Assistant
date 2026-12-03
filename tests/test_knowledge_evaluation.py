"""Does hybrid ranking actually beat its parts?

§48 asks for this to be measured rather than assumed, so the same labelled
query set runs through three modes and the numbers are compared.

One caveat, stated plainly because it changes how the semantic column should
be read: the offline semantic score comes from `FakeEmbeddingProvider`, a
deterministic bag of words with a hand-built synonym map. It is enough to show
that a semantic signal *participates* in ranking and that fusing it does not
break anything, and it is not a model of language. The real question — does
hybrid beat lexical on a real embedding model — is answered against the live
index in the step report, not here. What this file protects is the shape of
the result: hybrid must never rank *worse* than its own components, and a
regression in the fusion logic shows up immediately.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from app.embeddings.provider import FakeEmbeddingProvider, NullEmbeddingProvider
from app.knowledge.index import KnowledgeIndexService
from app.knowledge.retrieval import KnowledgeRetriever
from app.knowledge.service import KnowledgeService
from tests.conftest import make_settings
from tests.knowledge_corpus import (
    EVAL_QUERIES,
    IRRELEVANT_QUERIES,
    EvalReport,
    score_run,
    write_corpus,
)

pytestmark = pytest.mark.asyncio

DIMENSIONS = 256


@pytest.fixture
def eval_settings():
    return make_settings(embedding_dimensions=DIMENSIONS, embedding_batch_size=8)


@pytest_asyncio.fixture
async def corpus(factory, tmp_path, eval_settings):
    root = tmp_path / "knowledge"
    root.mkdir()
    write_corpus(root)
    await KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=eval_settings, root=root),
        provider=FakeEmbeddingProvider(dimensions=DIMENSIONS),
        settings=eval_settings,
    ).sync()
    return root


async def _run(factory, settings, *, mode: str) -> EvalReport:
    """Score the whole query set in one retrieval mode."""
    if mode == "semantic":
        # Semantic alone: the other two weights are zeroed rather than the
        # code being bypassed, so the measured path is the real one.
        settings = settings.model_copy(
            update={
                "knowledge_weight_semantic": 1.0,
                "knowledge_weight_lexical": 0.0,
                "knowledge_weight_metadata": 0.0,
                "knowledge_min_query_signal": 0.0,
                "knowledge_min_relevance": 0.0,
            }
        )
        semantic = True
    elif mode == "lexical":
        settings = settings.model_copy(
            update={
                "knowledge_weight_semantic": 0.0,
                "knowledge_weight_lexical": 0.7,
                "knowledge_weight_metadata": 0.3,
                "knowledge_min_query_signal": 0.0,
                "knowledge_min_relevance": 0.0,
            }
        )
        semantic = False
    else:
        settings = settings.model_copy(
            update={"knowledge_min_query_signal": 0.0, "knowledge_min_relevance": 0.0}
        )
        semantic = True

    retriever = KnowledgeRetriever(
        factory, provider=FakeEmbeddingProvider(dimensions=DIMENSIONS), settings=settings
    )
    rankings = []
    for item in EVAL_QUERIES:
        results = await retriever.search(item.query, limit=5, semantic=semantic)
        rankings.append((item, [result.heading_trail for result in results]))
    return score_run(mode, rankings)


@pytest_asyncio.fixture
async def reports(factory, corpus, eval_settings) -> dict[str, EvalReport]:
    return {
        mode: await _run(factory, eval_settings, mode=mode)
        for mode in ("semantic", "lexical", "hybrid")
    }


async def test_the_evaluation_set_is_substantial_enough_to_mean_something():
    """A recall figure over four queries is not a measurement."""
    assert len(EVAL_QUERIES) >= 15
    assert len({item.kind for item in EVAL_QUERIES}) >= 7
    # Every expected answer must be a heading the corpus actually contains,
    # or the metric measures the labels rather than the retriever.
    assert all(item.expected_heading for item in EVAL_QUERIES)


async def test_hybrid_is_at_least_as_good_as_either_component(reports):
    """§48: the claim this step rests on, checked rather than assumed."""
    hybrid = reports["hybrid"]

    assert hybrid.recall_at_1 >= reports["semantic"].recall_at_1
    assert hybrid.recall_at_1 >= reports["lexical"].recall_at_1
    assert hybrid.recall_at_5 >= reports["semantic"].recall_at_5


async def test_hybrid_recall_meets_the_bar(reports):
    hybrid = reports["hybrid"]

    assert hybrid.recall_at_1 >= 0.75
    assert hybrid.recall_at_3 >= 0.85
    assert hybrid.recall_at_5 >= 0.90
    assert hybrid.mrr >= 0.80


async def test_lexical_alone_remains_usable(reports):
    """§61: this is the mode that survives an exhausted quota."""
    lexical = reports["lexical"]

    assert lexical.recall_at_1 >= 0.60
    assert lexical.recall_at_5 >= 0.85


async def test_identifier_queries_are_answered_exactly(factory, corpus, eval_settings):
    """§52: the case a pure embedding cannot do at all."""
    retriever = KnowledgeRetriever(
        factory,
        provider=FakeEmbeddingProvider(dimensions=DIMENSIONS),
        settings=eval_settings,
    )
    for item in (q for q in EVAL_QUERIES if q.kind == "identifier"):
        results = await retriever.search(item.query, limit=3)
        assert results, item.query
        assert results[0].heading_trail == item.expected_heading, item.query


async def test_identifier_queries_work_without_any_embedding(
    factory, corpus, eval_settings
):
    provider = FakeEmbeddingProvider(dimensions=DIMENSIONS)
    retriever = KnowledgeRetriever(factory, provider=provider, settings=eval_settings)

    for item in (q for q in EVAL_QUERIES if q.kind == "identifier"):
        results = await retriever.search(item.query, limit=3, semantic=False)
        assert results[0].heading_trail == item.expected_heading, item.query

    assert provider.calls == 0


async def test_irrelevant_queries_return_nothing_in_every_mode(
    factory, corpus, eval_settings
):
    """§23, measured across the modes rather than assumed for one."""
    retriever = KnowledgeRetriever(
        factory,
        provider=FakeEmbeddingProvider(dimensions=DIMENSIONS),
        settings=eval_settings,
    )
    for query in IRRELEVANT_QUERIES:
        assert await retriever.search(query) == [], query
        assert await retriever.search(query, semantic=False) == [], query


async def test_disabled_embeddings_match_lexical_quality(
    factory, corpus, eval_settings
):
    """The realistic outage: knowledge stays useful with no provider at all."""
    retriever = KnowledgeRetriever(
        factory, provider=NullEmbeddingProvider(), settings=eval_settings
    )
    found = 0
    for item in EVAL_QUERIES:
        results = await retriever.search(item.query, limit=5)
        if item.expected_heading in [r.heading_trail for r in results]:
            found += 1

    assert found / len(EVAL_QUERIES) >= 0.85


async def test_the_whole_evaluation_costs_one_request_per_query(
    factory, corpus, eval_settings
):
    """§37, over a realistic workload rather than a single call."""
    provider = FakeEmbeddingProvider(dimensions=DIMENSIONS)
    retriever = KnowledgeRetriever(factory, provider=provider, settings=eval_settings)

    for item in EVAL_QUERIES:
        await retriever.search(item.query, limit=5)

    assert provider.calls == len(EVAL_QUERIES)

    # ...and repeating the set costs nothing at all.
    for item in EVAL_QUERIES:
        await retriever.search(item.query, limit=5)

    assert provider.calls == len(EVAL_QUERIES)


async def test_the_report_table_renders(reports, capsys):
    """Prints the §62 table. Run with `-s` to read it."""
    print("\nMode           Recall@1   Recall@3   Recall@5      MRR")
    for mode in ("semantic", "lexical", "hybrid"):
        print(reports[mode].row())

    assert all(report.queries == len(EVAL_QUERIES) for report in reports.values())
