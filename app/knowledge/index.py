"""Persisting the knowledge base, and keeping its vectors in step with it.

The filesystem is the source of truth and the database is a cache of it. That
single decision settles most of the design: sync never writes to `data/`,
never invents a row a file did not justify, and is always safe to run twice.

Cost model
----------
Embedding is the only part of this that costs anything, so the whole algorithm
exists to avoid it. A document whose hash is unchanged contributes nothing; a
document that changed contributes only the sections that actually moved. A
second sync immediately after a first makes zero requests, which is the
property the free-tier quota depends on and the one the tests assert hardest.

Failure model
-------------
Deliberately the opposite of `EmbeddingService`. There, a failed embedding is
swallowed so a chat turn still answers. Here, sync is something a person asked
for and is watching, so failures are counted and reported. What is never
allowed is a *lie*: a vector row is written only after a vector exists, so the
index can be incomplete but never wrong.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings, get_settings
from app.database.database import get_session_factory, session_scope
from app.embeddings.provider import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    NullEmbeddingProvider,
    build_embedding_provider,
)
from app.embeddings.vectors import normalize, pack, validate
from app.exceptions import BhishmaError
from app.knowledge.repository import KnowledgeIndexRepository
from app.knowledge.schemas import (
    KnowledgeChunk,
    KnowledgeChunkError,
    KnowledgeDocument,
    KnowledgeLoadError,
    LoadFailure,
)
from app.knowledge.service import KnowledgeService

logger = logging.getLogger(__name__)

# Bytes per stored dimension. float32, as `app/embeddings/vectors.py` packs.
BYTES_PER_DIMENSION = 4

# A file that exists but could not be read this time keeps whatever was last
# indexed for it (§51). A transient lock or an editor mid-save must not erase
# knowledge the user still has on disk.
#
# The two exclusions are not transient. An empty file is a valid file that
# says nothing, so it is no longer part of the knowledge set; a path that
# escapes the knowledge root should never have been indexed at all.
RETAIN_ON_FAILURE = frozenset(
    {
        LoadFailure.unreadable,
        LoadFailure.invalid_encoding,
        LoadFailure.too_large,
    }
)


# --- results ---------------------------------------------------------------


@dataclass
class KnowledgeSyncResult:
    """What one sync did, or would have done.

    Counts and identifiers only — never chunk content. This is printed to a
    terminal and written to a log, and the knowledge base is the user's
    private writing.
    """

    dry_run: bool = False
    mode: str = "incremental"

    documents_scanned: int = 0
    documents_added: int = 0
    documents_updated: int = 0
    documents_unchanged: int = 0
    documents_deleted: int = 0
    # Existed in the index, failed to load this time, and were kept.
    documents_retained: int = 0

    chunks_added: int = 0
    chunks_updated: int = 0
    chunks_unchanged: int = 0
    chunks_deleted: int = 0

    embeddings_created: int = 0
    embeddings_reused: int = 0
    embeddings_failed: int = 0
    # Needed a vector, but no embedding provider is configured.
    embeddings_skipped: int = 0

    # §64: what the run actually cost. `embedding_batches` is the number of
    # HTTP requests made, which is the number that matters under a quota.
    embedding_inputs: int = 0
    embedding_batches: int = 0

    provider: str = "none"
    model: str = "none"
    dimensions: int = 0

    load_errors: list[KnowledgeLoadError] = field(default_factory=list)
    chunk_errors: list[KnowledgeChunkError] = field(default_factory=list)
    # Short, safe descriptions of embedding failures. Never a provider body.
    failures: list[str] = field(default_factory=list)

    # How many chunks the plan says need a vector. Set for every run,
    # including a dry one — it is the number `--dry-run` exists to report,
    # and a dry run must never claim it *created* anything.
    embeddings_required: int = 0

    @property
    def changed(self) -> bool:
        """Whether this sync altered anything at all."""
        return bool(
            self.documents_added
            or self.documents_updated
            or self.documents_deleted
            or self.chunks_added
            or self.chunks_updated
            or self.chunks_deleted
            or self.embeddings_created
        )

    def render(self) -> str:
        """The report as the CLI prints it."""
        heading = "Knowledge Sync (dry run)" if self.dry_run else "Knowledge Sync"
        if self.mode != "incremental":
            heading = f"{heading} — {self.mode}"

        lines = [
            heading,
            "",
            f"Documents scanned:     {self.documents_scanned}",
            f"Documents added:       {self.documents_added}",
            f"Documents changed:     {self.documents_updated}",
            f"Documents unchanged:   {self.documents_unchanged}",
            f"Documents deleted:     {self.documents_deleted}",
        ]
        if self.documents_retained:
            lines.append(f"Documents retained:    {self.documents_retained}")
        lines += [
            "",
            f"Chunks added:          {self.chunks_added}",
            f"Chunks changed:        {self.chunks_updated}",
            f"Chunks unchanged:      {self.chunks_unchanged}",
            f"Chunks deleted:        {self.chunks_deleted}",
            "",
        ]

        if self.dry_run:
            # A dry run made no requests, so it reports the requirement. Any
            # other wording would read as work that had already happened.
            lines += [
                f"Embeddings required:   {self.embeddings_required}",
                f"Embeddings reusable:   {self.embeddings_reused}",
                "Embedding requests:    0 (nothing was sent)",
            ]
            return "\n".join(lines)

        lines += [
            f"Embeddings created:    {self.embeddings_created}",
            f"Embeddings reused:     {self.embeddings_reused}",
            f"Embeddings failed:     {self.embeddings_failed}",
        ]
        if self.embeddings_skipped:
            lines.append(f"Embeddings skipped:    {self.embeddings_skipped}")
        lines += [
            "",
            f"Embedding requests:    {self.embedding_batches}",
            f"Embedding inputs:      {self.embedding_inputs}",
            f"Embedding model:       {self.provider}/{self.model} "
            f"({self.dimensions}d)",
        ]
        return "\n".join(lines)

    def log_fields(self) -> dict[str, int]:
        """Counts safe to log. No paths, no headings, no content."""
        return {
            "documents_scanned": self.documents_scanned,
            "documents_added": self.documents_added,
            "documents_updated": self.documents_updated,
            "documents_deleted": self.documents_deleted,
            "chunks_added": self.chunks_added,
            "chunks_updated": self.chunks_updated,
            "chunks_deleted": self.chunks_deleted,
            "embeddings_created": self.embeddings_created,
            "embeddings_reused": self.embeddings_reused,
            "embeddings_failed": self.embeddings_failed,
            "embedding_batches": self.embedding_batches,
        }


@dataclass
class KnowledgeIndexStatus:
    """A snapshot of what the index currently holds."""

    documents: int = 0
    chunks: int = 0
    embedded_chunks: int = 0
    missing_embeddings: int = 0
    # Embedded, but in a vector space the current configuration cannot use.
    incompatible_embeddings: int = 0
    # Embedded from a chunk version that no longer exists.
    stale_embeddings: int = 0

    provider: str = "none"
    model: str = "none"
    dimensions: int = 0
    embeddings_enabled: bool = False

    issues: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not self.issues and not self.missing_embeddings

    def render(self) -> str:
        lines = [
            "Knowledge Index Status",
            "",
            f"Documents:             {self.documents}",
            f"Chunks:                {self.chunks}",
            f"Embedded chunks:       {self.embedded_chunks}",
            f"Missing embeddings:    {self.missing_embeddings}",
        ]
        if self.incompatible_embeddings:
            lines.append(f"Incompatible vectors:  {self.incompatible_embeddings}")
        if self.stale_embeddings:
            lines.append(f"Stale vectors:         {self.stale_embeddings}")
        lines += [
            "",
            # The model's identity, never the key that reaches it.
            f"Embedding provider:    {self.provider}",
            f"Embedding model:       {self.model}",
            f"Dimensions:            {self.dimensions}",
        ]
        if self.issues:
            lines.append("")
            lines.append("Integrity issues")
            lines.extend(f"  {issue}" for issue in self.issues)
        return "\n".join(lines)


# --- the plan --------------------------------------------------------------
#
# Sync computes a complete plan before touching anything. That is what makes
# `--dry-run` trustworthy: it runs the identical code path and simply stops
# before applying, so the numbers it prints are the numbers a real sync would
# produce rather than a second estimate that can drift from the first.


@dataclass
class _DocumentPlan:
    relative_path: str
    action: str  # add | update | unchanged | delete | retain
    document: KnowledgeDocument | None = None
    row_id: uuid.UUID | None = None

    add_chunks: list[KnowledgeChunk] = field(default_factory=list)
    update_chunks: list[KnowledgeChunk] = field(default_factory=list)
    unchanged_chunks: list[KnowledgeChunk] = field(default_factory=list)
    delete_chunk_ids: list[str] = field(default_factory=list)

    # Chunk ids whose vector must be produced or replaced.
    embed_chunk_ids: set[str] = field(default_factory=set)


class KnowledgeIndexService:
    """Keeps the knowledge tables in step with `data/`.

    Explicit only. Nothing here runs on startup, on a chat turn, or on a
    timer — a sync spends embedding quota, and quota should be spent when a
    person asks for it and not otherwise (§54).
    """

    def __init__(
        self,
        factory: async_sessionmaker | None = None,
        *,
        knowledge: KnowledgeService | None = None,
        provider: EmbeddingProvider | None = None,
        settings: Settings | None = None,
        batch_size: int | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._factory = factory or get_session_factory(self._settings)
        self._knowledge = knowledge or KnowledgeService(settings=self._settings)
        self._provider = provider or build_embedding_provider(self._settings)
        self._batch_size = max(1, batch_size or self._settings.embedding_batch_size)
        # One sync at a time. Two concurrent runs would both plan against the
        # same "before" state and the second would try to insert chunks the
        # first already created. A process-local lock is enough: Bhishma is
        # single-user and local, and distributed locking would be ceremony
        # for a problem that does not exist (§53).
        self._lock = asyncio.Lock()

    @property
    def knowledge(self) -> KnowledgeService:
        return self._knowledge

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    @property
    def embeddings_enabled(self) -> bool:
        return not isinstance(self._provider, NullEmbeddingProvider)

    @property
    def info(self) -> EmbeddingModelInfo:
        return self._provider.info

    # -- sync ---------------------------------------------------------------

    async def sync(
        self,
        *,
        dry_run: bool = False,
        force: bool = False,
        reembed: bool = False,
    ) -> KnowledgeSyncResult:
        """Bring the index in step with the filesystem.

        `force` reprocesses every document and regenerates every vector.
        `reembed` keeps the structural diff but regenerates every vector, for
        when the embedding model changed and the documents did not.
        """
        async with self._lock:
            return await self._sync(dry_run=dry_run, force=force, reembed=reembed)

    async def _sync(
        self, *, dry_run: bool, force: bool, reembed: bool
    ) -> KnowledgeSyncResult:
        info = self._provider.info
        result = KnowledgeSyncResult(
            dry_run=dry_run,
            mode="rebuild" if force else ("reembed" if reembed else "incremental"),
            provider=info.provider,
            model=info.model,
            dimensions=info.dimensions,
        )

        # A fresh scan every time. The cached one is a snapshot, and a sync
        # that reported on stale files would be worse than useless.
        scan = self._knowledge.load_chunks(refresh=True)
        result.load_errors = list(scan.load_errors)
        result.chunk_errors = list(scan.chunk_errors)
        result.documents_scanned = scan.documents_loaded

        documents = {
            document.relative_path: document
            for document in self._knowledge.load().documents
        }
        chunks_by_path = scan.by_document()

        # Paths that exist on disk but failed to load in a way that should not
        # cost the user their indexed knowledge.
        retained = {
            error.relative_path
            for error in scan.load_errors
            if error.reason in RETAIN_ON_FAILURE
        }

        async with session_scope(self._factory) as session:
            repo = KnowledgeIndexRepository(session)
            plans = await self._plan(
                repo,
                documents=documents,
                chunks_by_path=chunks_by_path,
                retained=retained,
                force=force,
                reembed=reembed,
            )

        _tally(result, plans)

        if dry_run:
            # Nothing was written and nothing will be embedded. The counts
            # above already describe the work, which is the whole point.
            logger.info("Knowledge sync (dry run): %s", result.log_fields())
            return result

        embed_targets = await self._apply(plans)
        await self._embed(embed_targets, result)

        logger.info("Knowledge sync: %s", result.log_fields())
        return result

    async def _plan(
        self,
        repo: KnowledgeIndexRepository,
        *,
        documents: dict[str, KnowledgeDocument],
        chunks_by_path: dict[str, list[KnowledgeChunk]],
        retained: set[str],
        force: bool,
        reembed: bool,
    ) -> list[_DocumentPlan]:
        """Decide everything, write nothing."""
        existing = await repo.documents_by_path()
        plans: list[_DocumentPlan] = []

        for path in sorted(documents):
            document = documents[path]
            chunks = chunks_by_path.get(path, [])
            row = existing.get(path)

            if row is None:
                plans.append(
                    _DocumentPlan(
                        relative_path=path,
                        action="add",
                        document=document,
                        add_chunks=list(chunks),
                        # Every chunk of a new document is new.
                        embed_chunk_ids={chunk.chunk_id for chunk in chunks},
                    )
                )
                continue

            # §12: the document hash is the cheap first question. It decides
            # whether the *document* counts as changed. The chunk diff below
            # runs either way, because the chunks are already parsed and in
            # memory — comparing them costs nothing and is what repairs an
            # index whose rows went missing under an unchanged file.
            unchanged = row.content_hash == document.content_hash and not force
            plan = _DocumentPlan(
                relative_path=path,
                action="unchanged" if unchanged else "update",
                document=document,
                row_id=row.id,
            )
            await self._plan_chunks(
                repo, plan, chunks=chunks, force=force, reembed=reembed
            )
            plans.append(plan)

        for path, row in existing.items():
            if path in documents:
                continue
            if path in retained:
                # The file is there and unreadable right now. Keep what we
                # have and say so, rather than deleting knowledge because of
                # a lock or a half-written save (§51).
                plans.append(
                    _DocumentPlan(relative_path=path, action="retain", row_id=row.id)
                )
                continue
            plans.append(
                _DocumentPlan(relative_path=path, action="delete", row_id=row.id)
            )

        return plans

    async def _plan_chunks(
        self,
        repo: KnowledgeIndexRepository,
        plan: _DocumentPlan,
        *,
        chunks: list[KnowledgeChunk],
        force: bool,
        reembed: bool,
    ) -> None:
        """The §13 diff: match by `chunk_id`, compare by `chunk_hash`."""
        assert plan.row_id is not None
        stored = await repo.chunks_by_id(plan.row_id)
        vectors = await repo.embeddings_for([row.id for row in stored.values()])
        info = self._provider.info

        for chunk in chunks:
            row = stored.get(chunk.chunk_id)
            if row is None:
                plan.add_chunks.append(chunk)
                plan.embed_chunk_ids.add(chunk.chunk_id)
                continue

            if row.chunk_hash != chunk.chunk_hash or force:
                plan.update_chunks.append(chunk)
                plan.embed_chunk_ids.add(chunk.chunk_id)
                continue

            plan.unchanged_chunks.append(chunk)
            # §17 and §18. The text is unchanged, which settles the chunk but
            # not the vector: the row may be missing, may have been written
            # from an older version of this section, or may belong to a model
            # that is no longer configured. Any of those means re-embed,
            # without the source file having to change.
            vector = vectors.get(row.id)
            if (
                reembed
                or vector is None
                or vector.content_hash != chunk.chunk_hash
                or not vector.matches_space(
                    info.provider, info.model, info.dimensions
                )
                or len(vector.embedding)
                != vector.dimensions * BYTES_PER_DIMENSION
            ):
                plan.embed_chunk_ids.add(chunk.chunk_id)

        current = {chunk.chunk_id for chunk in chunks}
        plan.delete_chunk_ids = sorted(set(stored) - current)

    async def _apply(self, plans: list[_DocumentPlan]) -> list[tuple[str, str]]:
        """Write the structural changes and report what still needs a vector.

        Returns `(chunk_id, text)` pairs for the embedding pass, which happens
        afterwards and outside any transaction: a provider call can take
        seconds, and holding SQLite's write lock across it would block every
        other reader for no reason.

        Committed per document (§52). A document is either fully re-indexed or
        not touched, so a failure halfway through a knowledge base cannot
        leave one file's chunks half replaced.
        """
        targets: list[tuple[str, str]] = []
        by_id: dict[str, KnowledgeChunk] = {}

        async with session_scope(self._factory) as session:
            repo = KnowledgeIndexRepository(session)

            for plan in plans:
                if plan.action == "retain":
                    continue

                if plan.action == "delete":
                    row = await repo.get_document(plan.relative_path)
                    if row is not None:
                        await repo.delete_document(row)
                    await session.commit()
                    continue

                assert plan.document is not None
                if plan.action == "add":
                    row = await repo.add_document(plan.document)
                else:
                    row = await repo.get_document(plan.relative_path)
                    if row is None:  # pragma: no cover - concurrent deletion
                        continue
                    if plan.action == "update":
                        await repo.update_document(row, plan.document)
                    else:
                        await repo.touch_document(row)

                stored = await repo.chunks_by_id(row.id)
                for chunk_id in plan.delete_chunk_ids:
                    existing = stored.get(chunk_id)
                    if existing is not None:
                        await repo.delete_chunk(existing)

                for chunk in plan.add_chunks:
                    await repo.add_chunk(row.id, chunk)
                    by_id[chunk.chunk_id] = chunk

                for chunk in plan.update_chunks:
                    existing = stored.get(chunk.chunk_id)
                    if existing is None:  # pragma: no cover - raced insert
                        await repo.add_chunk(row.id, chunk)
                    else:
                        await repo.update_chunk(existing, chunk)
                    by_id[chunk.chunk_id] = chunk

                for chunk in plan.unchanged_chunks:
                    by_id[chunk.chunk_id] = chunk

                await session.commit()

        for plan in plans:
            for chunk_id in sorted(plan.embed_chunk_ids):
                chunk = by_id.get(chunk_id)
                if chunk is not None:
                    # §9: the contextual form, not the bare body. "Bhishma" is
                    # not a searchable passage; the same text under its
                    # document and heading is.
                    targets.append((chunk_id, chunk.contextual_content))
        return targets

    async def _embed(
        self, targets: list[tuple[str, str]], result: KnowledgeSyncResult
    ) -> None:
        """Produce and store the vectors the plan asked for."""
        if not targets:
            return

        if not self.embeddings_enabled:
            result.embeddings_skipped = len(targets)
            result.failures.append(
                "Embeddings are disabled (EMBEDDING_PROVIDER=none); "
                f"{len(targets)} chunk(s) indexed without vectors."
            )
            return

        info = self._provider.info

        for start in range(0, len(targets), self._batch_size):
            batch = targets[start : start + self._batch_size]
            texts = [text for _, text in batch]

            result.embedding_batches += 1
            result.embedding_inputs += len(texts)
            try:
                vectors = await self._provider.embed(texts)
            except BhishmaError as exc:
                # §16: this batch is lost, the ones before it are already
                # committed, and the ones after it still run. Nothing was
                # written for these chunks, so the next sync retries them
                # without the user editing a thing.
                result.embeddings_failed += len(batch)
                result.failures.append(
                    f"{len(batch)} chunk(s) failed to embed: {exc.user_message}"
                )
                logger.warning(
                    "Knowledge embedding batch failed: %s", type(exc).__name__
                )
                continue
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                result.embeddings_failed += len(batch)
                result.failures.append(
                    f"{len(batch)} chunk(s) failed to embed: {type(exc).__name__}"
                )
                logger.exception("Unexpected knowledge embedding failure")
                continue

            if len(vectors) != len(batch):
                result.embeddings_failed += len(batch)
                result.failures.append(
                    f"{len(batch)} chunk(s) failed to embed: "
                    f"the provider returned {len(vectors)} vectors for "
                    f"{len(batch)} inputs."
                )
                continue

            await self._store_batch(batch, vectors, info, result)

    async def _store_batch(
        self,
        batch: list[tuple[str, str]],
        vectors: list[list[float]],
        info: EmbeddingModelInfo,
        result: KnowledgeSyncResult,
    ) -> None:
        """Persist one batch of vectors, validating each before it is written."""
        async with session_scope(self._factory) as session:
            repo = KnowledgeIndexRepository(session)
            for (chunk_id, _text), vector in zip(batch, vectors, strict=True):
                row = await repo.get_chunk(chunk_id)
                if row is None:  # pragma: no cover - deleted mid-sync
                    result.embeddings_failed += 1
                    continue
                try:
                    # §19: a vector of the wrong width is not a degraded
                    # vector, it is a vector from a different space, and
                    # storing it would corrupt every later comparison.
                    checked = validate(vector, expected_dimensions=info.dimensions)
                except BhishmaError as exc:
                    result.embeddings_failed += 1
                    result.failures.append(f"malformed vector rejected: {exc.user_message}")
                    continue

                # §8: normalised here as well as in the provider. Idempotent
                # for a unit vector, and the one place that guarantees it for
                # a provider whose contract we do not control — Gemini's
                # reduced-dimension output was measured non-unit in Phase 8.
                await repo.store_embedding(
                    chunk_row=row,
                    provider=info.provider,
                    model=info.model,
                    dimensions=info.dimensions,
                    embedding=pack(normalize(checked)),
                    content_hash=row.chunk_hash,
                )
                result.embeddings_created += 1

    # -- rebuild ------------------------------------------------------------

    async def rebuild(self) -> KnowledgeSyncResult:
        """Reprocess everything and regenerate every vector (§28)."""
        return await self.sync(force=True)

    async def reembed(self) -> KnowledgeSyncResult:
        """Keep the structure, regenerate every vector (§29)."""
        return await self.sync(reembed=True)

    async def clear(self) -> int:
        """Empty the index entirely. Documents on disk are untouched."""
        async with self._lock, session_scope(self._factory) as session:
            return await KnowledgeIndexRepository(session).delete_everything()

    # -- inspection ---------------------------------------------------------

    async def status(self) -> KnowledgeIndexStatus:
        """Counts and integrity, without printing a word of content."""
        info = self._provider.info
        status = KnowledgeIndexStatus(
            provider=info.provider,
            model=info.model,
            dimensions=info.dimensions,
            embeddings_enabled=self.embeddings_enabled,
        )

        async with session_scope(self._factory) as session:
            repo = KnowledgeIndexRepository(session)
            documents = await repo.documents()
            chunks = await repo.all_chunks()
            status.documents = len(documents)
            status.chunks = len(chunks)

            document_ids = {row.id for row in documents}
            for chunk in chunks:
                vector = chunk.embedding
                if vector is None:
                    status.missing_embeddings += 1
                    continue

                status.embedded_chunks += 1
                if not vector.matches_space(
                    info.provider, info.model, info.dimensions
                ):
                    status.incompatible_embeddings += 1
                if vector.content_hash != chunk.chunk_hash:
                    status.stale_embeddings += 1
                # §38: the blob must be exactly `dimensions × 4` bytes. A
                # short blob would silently unpack into a shorter vector and
                # every comparison against it would raise or, worse, quietly
                # return zero.
                expected = vector.dimensions * BYTES_PER_DIMENSION
                if len(vector.embedding) != expected:
                    status.issues.append(
                        f"chunk {chunk.chunk_id[:12]}: vector is "
                        f"{len(vector.embedding)} bytes, expected {expected}"
                    )

                # Foreign keys should make this impossible. Checked anyway,
                # because "should" and "does" are different claims and SQLite
                # enforces cascades only with a pragma set per connection.
                if chunk.document_id not in document_ids:
                    status.issues.append(
                        f"chunk {chunk.chunk_id[:12]}: no such document"
                    )

            seen: dict[str, int] = {}
            for row in documents:
                seen[row.relative_path] = seen.get(row.relative_path, 0) + 1
            for path, count in seen.items():
                if count > 1:
                    status.issues.append(f"{path}: indexed {count} times")

            orphans = await self._orphan_embeddings(repo, chunks)
            if orphans:
                status.issues.append(f"{orphans} vector(s) with no chunk")

        return status

    async def _orphan_embeddings(
        self, repo: KnowledgeIndexRepository, chunks: list
    ) -> int:
        known = {chunk.id for chunk in chunks}
        rows = await repo.all_embeddings()
        return sum(1 for row in rows if row.knowledge_chunk_id not in known)

    async def embedding_states(self) -> dict[str, dict[str, object]]:
        """Embedding state for every indexed chunk, keyed by `chunk_id`.

        One query for the whole index rather than one per chunk, because the
        caller is a listing: showing "embedded: yes" beside sixty chunks
        should not cost sixty round trips.
        """
        async with session_scope(self._factory) as session:
            rows = await KnowledgeIndexRepository(session).all_chunks()
            states: dict[str, dict[str, object]] = {}
            for row in rows:
                vector = row.embedding
                states[row.chunk_id] = {
                    "embedded": vector is not None,
                    "model": vector.model if vector else None,
                    "dimensions": vector.dimensions if vector else None,
                    "current": bool(
                        vector and vector.content_hash == row.chunk_hash
                    ),
                }
            return states

    async def chunk_report(self, chunk_id: str) -> dict[str, object] | None:
        """Embedding state for one chunk (§33). Metadata, never the vector."""
        async with session_scope(self._factory) as session:
            row = await KnowledgeIndexRepository(session).get_chunk(chunk_id)
            if row is None:
                return None
            vector = row.embedding
            return {
                "chunk_id": row.chunk_id,
                "relative_path": row.document.relative_path,
                "heading_trail": row.heading_trail,
                "chunk_hash": row.chunk_hash,
                "token_estimate": row.token_estimate,
                "embedded": vector is not None,
                "model": vector.model if vector else None,
                "dimensions": vector.dimensions if vector else None,
                "current": bool(vector and vector.content_hash == row.chunk_hash),
            }


def _tally(result: KnowledgeSyncResult, plans: list[_DocumentPlan]) -> None:
    """Turn a plan into the numbers the report prints.

    Separate from planning so a dry run and a real run cannot disagree: both
    count the same plan with the same function.
    """
    for plan in plans:
        if plan.action == "add":
            result.documents_added += 1
        elif plan.action == "update":
            result.documents_updated += 1
        elif plan.action == "unchanged":
            result.documents_unchanged += 1
        elif plan.action == "delete":
            result.documents_deleted += 1
        elif plan.action == "retain":
            result.documents_retained += 1

        result.chunks_added += len(plan.add_chunks)
        result.chunks_updated += len(plan.update_chunks)
        result.chunks_unchanged += len(plan.unchanged_chunks)
        result.chunks_deleted += len(plan.delete_chunk_ids)

    needed = sum(len(plan.embed_chunk_ids) for plan in plans)
    total = sum(
        len(plan.add_chunks) + len(plan.update_chunks) + len(plan.unchanged_chunks)
        for plan in plans
    )
    # Reuse is decided by the plan, not by the embedding pass: a chunk whose
    # vector is still valid is reused whether or not any request is made
    # afterwards, and counting it later would make a failed run look as though
    # it had also lost the vectors it never touched.
    result.embeddings_required = needed
    result.embeddings_reused = total - needed
