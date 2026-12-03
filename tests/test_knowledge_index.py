"""Persistent knowledge index and embedding sync (Step 4).

Entirely offline. Every test uses `FakeEmbeddingProvider` or a purpose-built
stub, so the whole file makes zero external requests — and several tests
assert exactly that by counting provider calls, which is the property the
free-tier quota depends on.

The knowledge base under test is written into `tmp_path` rather than read from
`data/`. The user's own Markdown is never edited to prove a feature works.
"""

from __future__ import annotations

import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.database.models import (
    KnowledgeChunkRow,
    KnowledgeDocumentRow,
    KnowledgeEmbedding,
)
from app.embeddings.provider import (
    EmbeddingModelInfo,
    FakeEmbeddingProvider,
    NullEmbeddingProvider,
)
from app.embeddings.vectors import normalize, pack, unpack
from app.exceptions import NetworkError, QuotaExceededError
from app.knowledge.index import (
    BYTES_PER_DIMENSION,
    KnowledgeIndexService,
    KnowledgeSyncResult,
)
from app.knowledge.repository import KnowledgeIndexRepository
from app.knowledge.service import KnowledgeService
from tests.conftest import make_settings

pytestmark = pytest.mark.asyncio


# --- fixtures --------------------------------------------------------------

PYTHON_DOC = """# Python

## Basics

Python is dynamically typed and reads close to pseudocode.

## Current Project

Bhishma is a personal assistant built on the Agents SDK.

## Testing

Pytest with asyncio, and no network calls in the default suite.
"""

FASTAPI_DOC = """# FastAPI

## Routing

Routes are declared with decorators and typed parameters.

## Dependencies

Dependency injection resolves per request.
"""


@pytest.fixture
def knowledge_root(tmp_path):
    """A small knowledge base on disk, in the shape `data/` has."""
    root = tmp_path / "knowledge"
    (root / "learning").mkdir(parents=True)
    (root / "learning" / "python.md").write_text(PYTHON_DOC, encoding="utf-8")
    (root / "learning" / "fastapi.md").write_text(FASTAPI_DOC, encoding="utf-8")
    return root


@pytest.fixture
def provider():
    return FakeEmbeddingProvider(dimensions=64)


@pytest.fixture
def index_settings():
    # A small batch, so batching is actually exercised by a handful of chunks
    # rather than only by a knowledge base nobody has yet.
    return make_settings(embedding_dimensions=64, embedding_batch_size=4)


@pytest.fixture
def index(factory, knowledge_root, provider, index_settings) -> KnowledgeIndexService:
    return KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=index_settings, root=knowledge_root),
        provider=provider,
        settings=index_settings,
    )


def make_index(factory, root, provider, settings) -> KnowledgeIndexService:
    """A second service over the same database, for model-change tests."""
    return KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=settings, root=root),
        provider=provider,
        settings=settings,
    )


@pytest_asyncio.fixture
async def synced(index):
    """An index that has completed one full sync."""
    await index.sync()
    return index


async def _rows(factory: async_sessionmaker, model):
    async with factory() as session:
        return list(await session.scalars(sa.select(model)))


# --- initial sync ----------------------------------------------------------


async def test_first_sync_indexes_every_document(index, factory):
    result = await index.sync()

    assert result.documents_scanned == 2
    assert result.documents_added == 2
    assert result.documents_unchanged == 0
    assert result.chunks_added > 0
    assert result.chunks_deleted == 0
    assert len(await _rows(factory, KnowledgeDocumentRow)) == 2


async def test_first_sync_embeds_every_chunk(index, provider, factory):
    result = await index.sync()

    assert result.embeddings_created == result.chunks_added
    assert result.embeddings_reused == 0
    assert result.embeddings_failed == 0
    vectors = await _rows(factory, KnowledgeEmbedding)
    assert len(vectors) == result.chunks_added
    assert provider.calls == result.embedding_batches


async def test_relative_paths_are_stored_not_absolute(synced, factory):
    rows = await _rows(factory, KnowledgeDocumentRow)
    paths = sorted(row.relative_path for row in rows)

    assert paths == ["learning/fastapi.md", "learning/python.md"]
    for path in paths:
        assert "\\" not in path
        assert ":" not in path  # no drive letter survived


async def test_heading_path_is_stored_as_a_list(synced, factory):
    rows = await _rows(factory, KnowledgeChunkRow)
    row = next(row for row in rows if "Basics" in row.heading_trail)

    assert isinstance(row.heading_path, list)
    assert row.heading_path == ["Python", "Basics"]
    assert row.heading_trail == "Python > Basics"


async def test_contextual_content_is_what_gets_embedded(index, provider):
    await index.sync()

    assert provider.embedded_texts
    for text in provider.embedded_texts:
        # §9: the heading context is part of the embedded text, so a body of
        # "Bhishma" is still a searchable passage.
        assert text.startswith("Document: ")


async def test_embedding_records_the_chunk_version_it_came_from(synced, factory):
    async with factory() as session:
        rows = await KnowledgeIndexRepository(session).all_chunks()
        for row in rows:
            assert row.embedding is not None
            assert row.embedding.content_hash == row.chunk_hash


# --- second sync: the cost guarantee ---------------------------------------


async def test_second_sync_changes_nothing(synced):
    result = await synced.sync()

    assert result.documents_unchanged == 2
    assert result.documents_added == 0
    assert result.documents_updated == 0
    assert result.chunks_added == 0
    assert result.chunks_updated == 0
    assert result.chunks_deleted == 0


async def test_second_sync_makes_zero_embedding_requests(synced, provider):
    provider.calls = 0
    result = await synced.sync()

    # §22 and §62: the single most important number in Step 4.
    assert provider.calls == 0
    assert result.embedding_batches == 0
    assert result.embeddings_created == 0
    assert result.embeddings_reused == result.chunks_unchanged


async def test_second_sync_reuses_the_same_vectors(synced, factory):
    before = {
        row.knowledge_chunk_id: row.embedding
        for row in await _rows(factory, KnowledgeEmbedding)
    }
    await synced.sync()
    after = {
        row.knowledge_chunk_id: row.embedding
        for row in await _rows(factory, KnowledgeEmbedding)
    }

    assert before == after


# --- changed content -------------------------------------------------------


async def test_editing_one_section_re_embeds_only_that_chunk(
    synced, knowledge_root, provider
):
    """§43: the test the whole incremental design exists to pass."""
    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace(
            "Pytest with asyncio, and no network calls in the default suite.",
            "Pytest with asyncio, and strictly no network calls anywhere.",
        ),
        encoding="utf-8",
    )
    provider.calls = 0
    provider.embedded_texts.clear()

    result = await synced.sync()

    assert result.documents_updated == 1
    assert result.documents_unchanged == 1
    assert result.chunks_updated == 1
    assert result.chunks_added == 0
    assert result.chunks_deleted == 0
    assert result.embeddings_created == 1
    assert provider.calls == 1
    assert len(provider.embedded_texts) == 1
    assert "Testing" in provider.embedded_texts[0]


async def test_editing_a_section_updates_its_stored_content(
    synced, knowledge_root, factory
):
    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace("dynamically typed", "duck typed"), encoding="utf-8"
    )
    await synced.sync()

    rows = await _rows(factory, KnowledgeChunkRow)
    row = next(row for row in rows if "Basics" in row.heading_trail)
    assert "duck typed" in row.content
    assert "dynamically typed" not in row.content


async def test_renaming_a_heading_counts_as_a_change(
    synced, knowledge_root, provider
):
    """§44: the body is byte-identical; only the heading moved."""
    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace("## Current Project", "## Active Project"),
        encoding="utf-8",
    )
    provider.calls = 0

    result = await synced.sync()

    # The heading is part of `chunk_id` as well as `chunk_hash`, so a rename
    # is an old section leaving and a new one arriving rather than an edit.
    assert result.chunks_added == 1
    assert result.chunks_deleted == 1
    assert result.embeddings_created == 1
    assert provider.calls == 1


async def test_a_heading_rename_leaves_sibling_embeddings_alone(
    synced, knowledge_root, factory
):
    before = len(await _rows(factory, KnowledgeEmbedding))
    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace("## Current Project", "## Active Project"),
        encoding="utf-8",
    )
    result = await synced.sync()

    assert result.chunks_unchanged >= 2
    assert len(await _rows(factory, KnowledgeEmbedding)) == before


# --- structural change -----------------------------------------------------


async def test_inserting_a_section_preserves_other_identities(
    synced, knowledge_root, factory, provider
):
    """§45: the payoff for Step 3's heading-scoped chunk ids."""
    before = {row.chunk_id for row in await _rows(factory, KnowledgeChunkRow)}
    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace(
            "## Basics",
            "## Installation\n\nUse pyenv on macOS and the installer on Windows.\n\n## Basics",
        ),
        encoding="utf-8",
    )
    provider.calls = 0

    result = await synced.sync()

    after = {row.chunk_id for row in await _rows(factory, KnowledgeChunkRow)}
    assert before < after                    # every old id survived
    assert len(after - before) == 1
    assert result.chunks_added == 1
    assert result.chunks_deleted == 0
    assert result.embeddings_created == 1


async def test_deleting_a_section_removes_its_chunk_and_vector(
    synced, knowledge_root, factory
):
    """§46."""
    before_chunks = len(await _rows(factory, KnowledgeChunkRow))
    before_vectors = len(await _rows(factory, KnowledgeEmbedding))

    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace(
            "## Testing\n\nPytest with asyncio, and no network calls in the default suite.\n",
            "",
        ),
        encoding="utf-8",
    )
    result = await synced.sync()

    assert result.chunks_deleted == 1
    assert len(await _rows(factory, KnowledgeChunkRow)) == before_chunks - 1
    assert len(await _rows(factory, KnowledgeEmbedding)) == before_vectors - 1


async def test_deleting_a_section_costs_no_embedding_requests(
    synced, knowledge_root, provider
):
    path = knowledge_root / "learning" / "python.md"
    path.write_text(
        PYTHON_DOC.replace(
            "## Testing\n\nPytest with asyncio, and no network calls in the default suite.\n",
            "",
        ),
        encoding="utf-8",
    )
    provider.calls = 0
    await synced.sync()

    assert provider.calls == 0


# --- document lifecycle ----------------------------------------------------


async def test_a_new_document_is_added(synced, knowledge_root, factory):
    (knowledge_root / "projects").mkdir()
    (knowledge_root / "projects" / "bhishma.md").write_text(
        "# Bhishma\n\n## Goal\n\nA private assistant that remembers.\n",
        encoding="utf-8",
    )
    result = await synced.sync()

    assert result.documents_added == 1
    assert result.documents_unchanged == 2
    assert len(await _rows(factory, KnowledgeDocumentRow)) == 3


async def test_deleting_a_file_removes_its_index_entirely(
    synced, knowledge_root, factory
):
    """§47."""
    (knowledge_root / "learning" / "fastapi.md").unlink()
    result = await synced.sync()

    assert result.documents_deleted == 1
    rows = await _rows(factory, KnowledgeDocumentRow)
    assert [row.relative_path for row in rows] == ["learning/python.md"]

    chunks = await _rows(factory, KnowledgeChunkRow)
    assert all("fastapi" not in row.document_hash for row in chunks)
    assert chunks  # the other document is untouched


async def test_deleting_a_file_removes_its_vectors(synced, knowledge_root, factory):
    async with factory() as session:
        rows = await KnowledgeIndexRepository(session).all_chunks()
        doomed = {
            row.embedding.id
            for row in rows
            if row.document_hash and "Routing" in row.contextual_content
        }
    assert doomed

    (knowledge_root / "learning" / "fastapi.md").unlink()
    await synced.sync()

    remaining = {row.id for row in await _rows(factory, KnowledgeEmbedding)}
    assert not (doomed & remaining)


async def test_restoring_a_file_recreates_its_index(synced, knowledge_root, factory):
    """§48: no archival cache, so a restored file is simply a new document."""
    path = knowledge_root / "learning" / "fastapi.md"
    path.unlink()
    await synced.sync()
    path.write_text(FASTAPI_DOC, encoding="utf-8")

    result = await synced.sync()

    assert result.documents_added == 1
    assert result.embeddings_created == result.chunks_added
    assert len(await _rows(factory, KnowledgeDocumentRow)) == 2


async def test_renaming_a_file_is_a_delete_and_an_add(
    synced, knowledge_root, factory
):
    """§49: rename detection is deliberately not built."""
    source = knowledge_root / "learning" / "fastapi.md"
    source.rename(knowledge_root / "learning" / "web.md")

    result = await synced.sync()

    assert result.documents_added == 1
    assert result.documents_deleted == 1
    paths = sorted(row.relative_path for row in await _rows(factory, KnowledgeDocumentRow))
    assert paths == ["learning/python.md", "learning/web.md"]


async def test_an_emptied_file_removes_its_indexed_knowledge(
    synced, knowledge_root, factory
):
    """§50: Step 2 skips an empty file, so it leaves the valid knowledge set."""
    (knowledge_root / "learning" / "fastapi.md").write_text("   \n\n", encoding="utf-8")

    result = await synced.sync()

    assert result.documents_deleted == 1
    paths = [row.relative_path for row in await _rows(factory, KnowledgeDocumentRow)]
    assert paths == ["learning/python.md"]


async def test_an_unreadable_file_keeps_its_last_good_index(
    synced, knowledge_root, factory
):
    """§51: a decode failure is not a deletion.

    Written as invalid UTF-8 rather than by changing permissions, because a
    permission test is unreliable on Windows and the policy under test is
    about *any* load failure that leaves the file in place.
    """
    (knowledge_root / "learning" / "fastapi.md").write_bytes(b"# FastAPI\n\xff\xfe bad")

    before = len(await _rows(factory, KnowledgeChunkRow))
    result = await synced.sync()

    assert result.documents_deleted == 0
    assert result.documents_retained == 1
    assert result.load_errors
    assert len(await _rows(factory, KnowledgeChunkRow)) == before
    paths = sorted(row.relative_path for row in await _rows(factory, KnowledgeDocumentRow))
    assert paths == ["learning/fastapi.md", "learning/python.md"]


async def test_a_broken_file_that_recovers_syncs_normally(
    synced, knowledge_root
):
    path = knowledge_root / "learning" / "fastapi.md"
    path.write_bytes(b"# FastAPI\n\xff\xfe bad")
    await synced.sync()
    path.write_text(FASTAPI_DOC, encoding="utf-8")

    result = await synced.sync()

    assert result.documents_retained == 0
    assert result.documents_unchanged == 2


# --- embedding repair ------------------------------------------------------


async def test_a_missing_vector_is_regenerated(synced, factory, provider):
    """§17: unchanged text, absent vector."""
    async with factory() as session:
        await session.execute(sa.delete(KnowledgeEmbedding).where(sa.true()))
        await session.commit()
    provider.calls = 0

    result = await synced.sync()

    assert result.chunks_unchanged == result.embeddings_created
    assert result.embeddings_reused == 0
    assert provider.calls > 0
    assert len(await _rows(factory, KnowledgeEmbedding)) == result.embeddings_created


async def test_one_missing_vector_regenerates_only_itself(synced, factory, provider):
    async with factory() as session:
        row = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        await session.delete(row)
        await session.commit()
    provider.calls = 0

    result = await synced.sync()

    assert result.embeddings_created == 1
    assert provider.calls == 1


async def test_a_stale_vector_hash_forces_a_re_embed(synced, factory):
    """A vector whose content_hash no longer matches its chunk is not current."""
    async with factory() as session:
        row = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        row.content_hash = "0" * 64
        await session.commit()

    result = await synced.sync()

    assert result.embeddings_created == 1


async def test_a_truncated_vector_blob_is_repaired(synced, factory):
    """§38: a blob of the wrong byte length is not a usable vector."""
    async with factory() as session:
        row = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        row.embedding = row.embedding[:-8]
        await session.commit()

    result = await synced.sync()

    assert result.embeddings_created == 1
    async with factory() as session:
        rows = list(await session.scalars(sa.select(KnowledgeEmbedding)))
    for row in rows:
        assert len(row.embedding) == row.dimensions * BYTES_PER_DIMENSION


# --- model change ----------------------------------------------------------


async def test_changing_the_model_invalidates_every_vector(
    synced, factory, knowledge_root, index_settings
):
    """§18: the documents did not change; the vector space did."""
    other = FakeEmbeddingProvider(dimensions=64, model="fake-embedding-002")
    service = make_index(factory, knowledge_root, other, index_settings)

    result = await service.sync()

    assert result.chunks_unchanged > 0
    assert result.chunks_updated == 0
    assert result.embeddings_created == result.chunks_unchanged
    assert result.embeddings_reused == 0
    rows = await _rows(factory, KnowledgeEmbedding)
    assert {row.model for row in rows} == {"fake-embedding-002"}


async def test_changing_the_dimensions_invalidates_every_vector(
    synced, factory, knowledge_root
):
    settings = make_settings(embedding_dimensions=32, embedding_batch_size=4)
    service = make_index(
        factory, knowledge_root, FakeEmbeddingProvider(dimensions=32), settings
    )

    result = await service.sync()

    assert result.embeddings_created > 0
    rows = await _rows(factory, KnowledgeEmbedding)
    assert {row.dimensions for row in rows} == {32}
    for row in rows:
        assert len(row.embedding) == 32 * BYTES_PER_DIMENSION


async def test_reverting_the_model_re_embeds_again(
    synced, factory, knowledge_root, index_settings, provider
):
    other = FakeEmbeddingProvider(dimensions=64, model="fake-embedding-002")
    await make_index(factory, knowledge_root, other, index_settings).sync()

    provider.calls = 0
    result = await synced.sync()

    assert result.embeddings_created > 0
    assert provider.calls > 0


# --- vector integrity ------------------------------------------------------


async def test_stored_vectors_are_unit_length(synced, factory):
    for row in await _rows(factory, KnowledgeEmbedding):
        vector = unpack(row.embedding)
        magnitude = sum(value * value for value in vector) ** 0.5
        assert magnitude == pytest.approx(1.0, abs=1e-5)


async def test_stored_vectors_have_the_expected_byte_length(synced, factory):
    for row in await _rows(factory, KnowledgeEmbedding):
        assert len(row.embedding) == row.dimensions * BYTES_PER_DIMENSION
        assert row.dimensions == 64


async def test_a_non_unit_provider_output_is_normalised_before_storage(
    factory, knowledge_root, index_settings
):
    """§8: provider contracts are not trusted, they are enforced here."""

    class _LongVectors:
        info = EmbeddingModelInfo("fake", "long", 64, 0.0, 1.0)

        async def embed(self, texts):
            # Deliberately not unit length, as Gemini's truncated vectors were.
            return [[3.0] * 64 for _ in texts]

    service = make_index(factory, knowledge_root, _LongVectors(), index_settings)
    await service.sync()

    for row in await _rows(factory, KnowledgeEmbedding):
        magnitude = sum(value * value for value in unpack(row.embedding)) ** 0.5
        assert magnitude == pytest.approx(1.0, abs=1e-5)


async def test_a_wrong_width_vector_is_never_stored(
    factory, knowledge_root, index_settings
):
    """§19: 1536 where 768 was expected is a different space, not a worse one."""

    class _WrongWidth:
        info = EmbeddingModelInfo("fake", "wide", 64, 0.0, 1.0)

        async def embed(self, texts):
            return [[0.1] * 128 for _ in texts]

    service = make_index(factory, knowledge_root, _WrongWidth(), index_settings)
    result = await service.sync()

    assert result.embeddings_created == 0
    assert result.embeddings_failed > 0
    assert await _rows(factory, KnowledgeEmbedding) == []
    # The chunks themselves are still indexed: the structure is correct even
    # though the vectors are not.
    assert await _rows(factory, KnowledgeChunkRow)


async def test_pack_and_unpack_round_trip():
    vector = normalize([0.5, -0.25, 0.125, 2.0])
    assert unpack(pack(vector)) == pytest.approx(vector, abs=1e-6)


# --- provider failure ------------------------------------------------------


async def test_a_provider_failure_leaves_the_structure_intact(
    factory, knowledge_root, index_settings
):
    """§15: the index may be incomplete, but it must never claim a vector."""

    class _Broken:
        info = EmbeddingModelInfo("fake", "broken", 64, 0.0, 1.0)

        async def embed(self, texts):
            raise NetworkError("provider unreachable")

    service = make_index(factory, knowledge_root, _Broken(), index_settings)
    result = await service.sync()

    assert result.chunks_added > 0
    assert result.embeddings_created == 0
    assert result.embeddings_failed == result.chunks_added
    assert result.failures
    assert await _rows(factory, KnowledgeChunkRow)
    assert await _rows(factory, KnowledgeEmbedding) == []


async def test_a_failed_embedding_retries_without_editing_the_source(
    factory, knowledge_root, index_settings, provider
):
    """§16: a later sync picks it up; no source file needs to change."""

    class _Broken:
        info = EmbeddingModelInfo("fake", "fake-embedding-001", 64, 0.0, 1.0)

        async def embed(self, texts):
            raise QuotaExceededError("out of quota")

    await make_index(factory, knowledge_root, _Broken(), index_settings).sync()

    service = make_index(factory, knowledge_root, provider, index_settings)
    result = await service.sync()

    assert result.documents_unchanged == 2
    assert result.chunks_added == 0
    assert result.embeddings_created > 0
    assert result.embeddings_failed == 0


async def test_one_failed_batch_does_not_lose_the_others(
    factory, knowledge_root, index_settings
):
    """§16 and §52: partial failure is partial, not total."""

    class _SecondBatchFails:
        info = EmbeddingModelInfo("fake", "flaky", 64, 0.0, 1.0)

        def __init__(self) -> None:
            self.calls = 0

        async def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise NetworkError("provider unreachable")
            return [normalize([1.0] + [0.0] * 63) for _ in texts]

    flaky = _SecondBatchFails()
    service = KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=index_settings, root=knowledge_root),
        provider=flaky,
        settings=index_settings,
        # Small enough that the failing batch is not the last one, which is
        # the whole point: the batches after it must still run.
        batch_size=2,
    )
    result = await service.sync()

    assert flaky.calls > 2                      # later batches still ran
    assert result.embeddings_created > 0
    assert result.embeddings_failed > 0
    stored = len(await _rows(factory, KnowledgeEmbedding))
    assert stored == result.embeddings_created


async def test_a_provider_returning_too_few_vectors_is_rejected(
    factory, knowledge_root, index_settings
):
    class _ShortBatch:
        info = EmbeddingModelInfo("fake", "short", 64, 0.0, 1.0)

        async def embed(self, texts):
            return [normalize([1.0] + [0.0] * 63) for _ in texts[:-1]]

    service = make_index(factory, knowledge_root, _ShortBatch(), index_settings)
    result = await service.sync()

    # Pairing a chunk with the wrong vector is worse than having no vector,
    # so the whole batch is discarded rather than partially trusted.
    assert result.embeddings_created == 0
    assert result.embeddings_failed > 0
    assert await _rows(factory, KnowledgeEmbedding) == []


async def test_embeddings_disabled_still_indexes_the_structure(
    factory, knowledge_root, index_settings
):
    service = make_index(
        factory, knowledge_root, NullEmbeddingProvider(), index_settings
    )
    result = await service.sync()

    assert result.chunks_added > 0
    assert result.embeddings_skipped == result.chunks_added
    assert result.embeddings_created == 0
    assert result.failures
    assert await _rows(factory, KnowledgeEmbedding) == []


# --- batching --------------------------------------------------------------


async def test_chunks_are_embedded_in_batches(index, provider):
    result = await index.sync()

    # Batch size is 4 in these settings, so a handful of chunks must not
    # become a request each (§20).
    assert result.embedding_batches < result.chunks_added
    assert result.embedding_batches == provider.calls
    assert result.embedding_inputs == result.chunks_added


async def test_batch_size_is_configurable(factory, knowledge_root, index_settings):
    provider = FakeEmbeddingProvider(dimensions=64)
    service = KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=index_settings, root=knowledge_root),
        provider=provider,
        settings=index_settings,
        batch_size=100,
    )
    result = await service.sync()

    assert result.embedding_batches == 1
    assert provider.calls == 1


# --- dry run ---------------------------------------------------------------


async def test_dry_run_reports_the_work_without_doing_it(index, provider, factory):
    """§27."""
    result = await index.sync(dry_run=True)

    assert result.dry_run is True
    assert result.documents_added == 2
    assert result.chunks_added > 0
    assert result.embeddings_required == result.chunks_added
    assert provider.calls == 0
    assert await _rows(factory, KnowledgeDocumentRow) == []
    assert await _rows(factory, KnowledgeEmbedding) == []


async def test_dry_run_predicts_exactly_what_the_real_sync_does(index, knowledge_root):
    await index.sync()
    (knowledge_root / "learning" / "python.md").write_text(
        PYTHON_DOC.replace("dynamically typed", "duck typed"), encoding="utf-8"
    )

    plan = await index.sync(dry_run=True)
    real = await index.sync()

    assert plan.documents_updated == real.documents_updated
    assert plan.chunks_updated == real.chunks_updated
    assert plan.chunks_added == real.chunks_added
    assert plan.chunks_deleted == real.chunks_deleted
    assert plan.embeddings_required == real.embeddings_created


async def test_dry_run_on_an_unchanged_index_reports_no_work(synced, provider):
    provider.calls = 0
    result = await synced.sync(dry_run=True)

    assert result.embeddings_required == 0
    assert result.changed is False
    assert provider.calls == 0


async def test_dry_run_render_does_not_claim_created_embeddings(index):
    text = (await index.sync(dry_run=True)).render()

    assert "dry run" in text
    assert "Embeddings required" in text
    assert "Embeddings created" not in text


# --- force and reembed -----------------------------------------------------


async def test_force_rebuild_re_embeds_everything(synced, provider, factory):
    """§28."""
    before = len(await _rows(factory, KnowledgeChunkRow))
    provider.calls = 0

    result = await synced.sync(force=True)

    assert result.mode == "rebuild"
    assert result.documents_updated == 2
    assert result.chunks_updated == before
    assert result.embeddings_created == before
    assert result.embeddings_reused == 0
    assert provider.calls > 0


async def test_force_rebuild_does_not_duplicate_rows(synced, factory):
    before = len(await _rows(factory, KnowledgeChunkRow))
    await synced.sync(force=True)

    assert len(await _rows(factory, KnowledgeChunkRow)) == before
    assert len(await _rows(factory, KnowledgeEmbedding)) == before


async def test_reembed_keeps_the_chunks_and_replaces_the_vectors(
    synced, factory, provider
):
    """§29."""
    chunk_ids = {row.chunk_id for row in await _rows(factory, KnowledgeChunkRow)}
    provider.calls = 0

    result = await synced.sync(reembed=True)

    assert result.mode == "reembed"
    assert result.chunks_updated == 0
    assert result.chunks_unchanged == len(chunk_ids)
    assert result.embeddings_created == len(chunk_ids)
    assert {row.chunk_id for row in await _rows(factory, KnowledgeChunkRow)} == chunk_ids


# --- foreign keys and cascades ---------------------------------------------


async def test_deleting_a_document_row_cascades_to_chunks_and_vectors(
    synced, factory
):
    """§35: SQLite honours this only with `PRAGMA foreign_keys=ON`."""
    async with factory() as session:
        row = await session.scalar(sa.select(KnowledgeDocumentRow).limit(1))
        await session.delete(row)
        await session.commit()

    async with factory() as session:
        chunks = list(await session.scalars(sa.select(KnowledgeChunkRow)))
        vectors = list(await session.scalars(sa.select(KnowledgeEmbedding)))

    assert chunks
    assert len(chunks) == len(vectors)
    assert all(row.document_id is not None for row in chunks)


async def test_deleting_a_chunk_row_cascades_to_its_vector(synced, factory):
    async with factory() as session:
        chunk = await session.scalar(sa.select(KnowledgeChunkRow).limit(1))
        chunk_id = chunk.id
        await session.delete(chunk)
        await session.commit()

    async with factory() as session:
        orphan = await session.scalar(
            sa.select(KnowledgeEmbedding).where(
                KnowledgeEmbedding.knowledge_chunk_id == chunk_id
            )
        )
    assert orphan is None


async def test_clearing_the_index_empties_all_three_tables(synced, factory):
    await synced.clear()

    assert await _rows(factory, KnowledgeDocumentRow) == []
    assert await _rows(factory, KnowledgeChunkRow) == []
    assert await _rows(factory, KnowledgeEmbedding) == []


# --- constraints -----------------------------------------------------------


async def test_a_duplicate_relative_path_is_rejected(synced, factory):
    """§36: one row per source file, enforced by the database."""
    async with factory() as session:
        session.add(
            KnowledgeDocumentRow(
                relative_path="learning/python.md",
                filename="python.md",
                stem="python",
                category="learning",
                content_hash="a" * 64,
                size_bytes=1,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()


async def test_a_duplicate_chunk_id_is_rejected(synced, factory):
    async with factory() as session:
        document = await session.scalar(sa.select(KnowledgeDocumentRow).limit(1))
        existing = await session.scalar(sa.select(KnowledgeChunkRow).limit(1))
        session.add(
            KnowledgeChunkRow(
                chunk_id=existing.chunk_id,
                document_id=document.id,
                chunk_index=99,
                heading_path=[],
                heading_trail="",
                content="x",
                contextual_content="x",
                chunk_hash="b" * 64,
                document_hash="c" * 64,
                token_estimate=1,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()


async def test_a_zero_dimension_vector_is_rejected(synced, factory):
    async with factory() as session:
        chunk = await session.scalar(sa.select(KnowledgeChunkRow).limit(1))
        session.add(
            KnowledgeEmbedding(
                knowledge_chunk_id=uuid.uuid4(),
                provider="fake",
                model="fake",
                dimensions=0,
                embedding=b"",
                content_hash="d" * 64,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()
        assert chunk is not None


async def test_an_inverted_line_range_is_rejected(synced, factory):
    async with factory() as session:
        document = await session.scalar(sa.select(KnowledgeDocumentRow).limit(1))
        session.add(
            KnowledgeChunkRow(
                chunk_id="deliberately-invalid",
                document_id=document.id,
                chunk_index=0,
                heading_path=[],
                heading_trail="",
                content="x",
                contextual_content="x",
                chunk_hash="e" * 64,
                document_hash="f" * 64,
                start_line=9,
                end_line=2,
                token_estimate=1,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()


# --- status and integrity --------------------------------------------------


async def test_status_reports_a_healthy_index(synced):
    status = await synced.status()

    assert status.documents == 2
    assert status.chunks == status.embedded_chunks
    assert status.missing_embeddings == 0
    assert status.issues == []
    assert status.healthy is True


async def test_status_reports_missing_embeddings(synced, factory):
    async with factory() as session:
        row = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        await session.delete(row)
        await session.commit()

    status = await synced.status()

    assert status.missing_embeddings == 1
    assert status.healthy is False


async def test_status_reports_an_incompatible_vector_space(
    synced, factory, knowledge_root, index_settings
):
    other = FakeEmbeddingProvider(dimensions=64, model="fake-embedding-002")
    status = await make_index(factory, knowledge_root, other, index_settings).status()

    assert status.incompatible_embeddings == status.embedded_chunks
    assert status.embedded_chunks > 0


async def test_status_detects_a_malformed_vector_blob(synced, factory):
    async with factory() as session:
        row = await session.scalar(sa.select(KnowledgeEmbedding).limit(1))
        row.embedding = row.embedding[:16]
        await session.commit()

    status = await synced.status()

    assert any("bytes" in issue for issue in status.issues)
    assert status.healthy is False


async def test_status_never_prints_the_api_key(synced, index_settings):
    text = (await synced.status()).render()

    assert index_settings.gemini_api_key.get_secret_value() not in text
    assert "key" not in text.lower()


async def test_status_render_reports_the_model_and_dimensions(synced):
    text = (await synced.status()).render()

    assert "fake-embedding-001" in text
    assert "64" in text


async def test_chunk_report_shows_embedding_state(synced, factory):
    row = (await _rows(factory, KnowledgeChunkRow))[0]
    report = await synced.chunk_report(row.chunk_id)

    assert report is not None
    assert report["embedded"] is True
    assert report["current"] is True
    assert report["model"] == "fake-embedding-001"
    assert report["dimensions"] == 64
    # §33: state, never the vector itself.
    assert "embedding" not in report


async def test_chunk_report_returns_none_for_an_unknown_chunk(synced):
    assert await synced.chunk_report("no-such-chunk") is None


async def test_embedding_states_covers_every_chunk(synced, factory):
    states = await synced.embedding_states()
    rows = await _rows(factory, KnowledgeChunkRow)

    assert len(states) == len(rows)
    assert all(state["embedded"] for state in states.values())


# --- reporting -------------------------------------------------------------


async def test_sync_result_render_is_content_free(index, knowledge_root):
    text = (await index.sync()).render()

    assert "Python is dynamically typed" not in text
    assert "Routing" not in text
    assert str(knowledge_root) not in text


async def test_log_fields_are_counts_only(index):
    fields = (await index.sync()).log_fields()

    assert all(isinstance(value, int) for value in fields.values())


async def test_an_empty_result_renders_without_error():
    assert "Knowledge Sync" in KnowledgeSyncResult().render()


# --- isolation from the rest of Bhishma ------------------------------------


async def test_sync_writes_nothing_to_the_source_directory(index, knowledge_root):
    """The loader's read-only guarantee has to survive indexing."""
    before = {
        path.relative_to(knowledge_root).as_posix(): path.read_bytes()
        for path in sorted(knowledge_root.rglob("*"))
        if path.is_file()
    }
    await index.sync()
    after = {
        path.relative_to(knowledge_root).as_posix(): path.read_bytes()
        for path in sorted(knowledge_root.rglob("*"))
        if path.is_file()
    }

    assert before == after


async def test_syncing_does_not_touch_memory_embeddings(synced, factory):
    """§2: the two vector stores stay separate."""
    from app.database.models import MemoryEmbedding

    assert await _rows(factory, MemoryEmbedding) == []
    assert await _rows(factory, KnowledgeEmbedding) != []


async def test_the_application_never_syncs_on_startup():
    """§54: startup must not spend quota.

    Asserted against the source rather than by running the app, because the
    thing being ruled out is a call that would be easy to add later and hard
    to notice.
    """
    from pathlib import Path

    source = Path(__file__).resolve().parent.parent / "app" / "main.py"
    text = source.read_text(encoding="utf-8")

    assert "KnowledgeIndexService" not in text
    assert "knowledge" not in text.lower()


async def test_the_agent_cannot_sync_the_index():
    """Chat reads the index; it must never be able to write it.

    Step 6 connected retrieval to chat, so the old "no knowledge import in
    app/agents" guard no longer holds. This is the part of it that still
    matters and always will: a sync spends embedding quota, and nothing on the
    request path — not the agent, not its tools — may trigger one.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "app"
    for folder in ("agents", "services", "api"):
        for source in (root / folder).rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            assert "KnowledgeIndexService" not in text, source
            assert ".sync(" not in text, source


async def test_concurrent_syncs_do_not_race(index, provider):
    """§53: two syncs in one process are serialised, not interleaved."""
    import asyncio

    first, second = await asyncio.gather(index.sync(), index.sync())

    # Whichever ran second found the work already done.
    done = sorted([first.chunks_added, second.chunks_added])
    assert done[0] == 0
    assert done[1] > 0
    assert provider.calls == first.embedding_batches + second.embedding_batches
