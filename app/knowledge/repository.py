"""Data access for the knowledge index.

One repository rather than three. Documents, chunks and embeddings are never
queried independently — every operation the sync performs spans at least two
of them, and splitting that across three classes would produce a service that
does nothing but coordinate them. §25 asks for exactly this restraint.

Pure SQL concerns. Nothing here decides *whether* a chunk should be
re-embedded; that judgement lives in `KnowledgeIndexService`.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database.base import utcnow
from app.database.models import (
    KnowledgeChunkRow,
    KnowledgeDocumentRow,
    KnowledgeEmbedding,
)
from app.knowledge.schemas import KnowledgeChunk, KnowledgeDocument

logger = logging.getLogger(__name__)


class KnowledgeIndexRepository:
    """Reads and writes the three knowledge tables."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # -- documents ----------------------------------------------------------

    async def documents(self) -> list[KnowledgeDocumentRow]:
        """Every indexed document, in path order."""
        rows = await self._session.scalars(
            sa.select(KnowledgeDocumentRow).order_by(KnowledgeDocumentRow.relative_path)
        )
        return list(rows)

    async def documents_by_path(self) -> dict[str, KnowledgeDocumentRow]:
        """The index keyed the way the filesystem addresses it."""
        return {row.relative_path: row for row in await self.documents()}

    async def get_document(self, relative_path: str) -> KnowledgeDocumentRow | None:
        return await self._session.scalar(
            sa.select(KnowledgeDocumentRow).where(
                KnowledgeDocumentRow.relative_path == relative_path
            )
        )

    async def add_document(self, document: KnowledgeDocument) -> KnowledgeDocumentRow:
        row = KnowledgeDocumentRow(
            relative_path=document.relative_path,
            filename=document.filename,
            stem=document.stem,
            category=document.category,
            content_hash=document.content_hash,
            size_bytes=document.size_bytes,
            last_indexed_at=utcnow(),
        )
        self._session.add(row)
        # Flushed here because the chunks that follow need the generated id.
        await self._session.flush()
        return row

    async def update_document(
        self, row: KnowledgeDocumentRow, document: KnowledgeDocument
    ) -> KnowledgeDocumentRow:
        """Refresh a document row from the file as it is now.

        `relative_path` is deliberately not updated: it is the identity this
        row was found by, so a change there is a different document (§49).
        """
        row.filename = document.filename
        row.stem = document.stem
        row.category = document.category
        row.content_hash = document.content_hash
        row.size_bytes = document.size_bytes
        row.last_indexed_at = utcnow()
        return row

    async def touch_document(self, row: KnowledgeDocumentRow) -> None:
        """Record that a document was checked and found unchanged."""
        row.last_indexed_at = utcnow()

    async def delete_document(self, row: KnowledgeDocumentRow) -> None:
        """Remove a document, its chunks and their vectors.

        The cascade does the work, and it is a database cascade rather than an
        ORM one so it holds even for a bulk delete. SQLite only honours it
        with `PRAGMA foreign_keys=ON`, which `database.py` sets per connection
        and `test_knowledge_index.py` verifies rather than trusts.
        """
        await self._session.delete(row)

    # -- chunks -------------------------------------------------------------

    async def chunks_for(self, document_id: uuid.UUID) -> list[KnowledgeChunkRow]:
        rows = await self._session.scalars(
            sa.select(KnowledgeChunkRow)
            .where(KnowledgeChunkRow.document_id == document_id)
            .order_by(KnowledgeChunkRow.chunk_index)
        )
        return list(rows)

    async def chunks_by_id(self, document_id: uuid.UUID) -> dict[str, KnowledgeChunkRow]:
        return {row.chunk_id: row for row in await self.chunks_for(document_id)}

    async def candidates(
        self,
        *,
        category: str | None = None,
        source_path: str | None = None,
    ) -> list[KnowledgeChunkRow]:
        """The chunks a search may rank, with document and vector attached.

        One query, not one per chunk: `selectinload` issues a second statement
        for each relationship in total rather than per row, so the whole
        candidate set costs three statements regardless of its size.

        Category and source are applied here rather than after scoring —
        architecturally the right place even though, at sixty chunks, it saves
        no measurable time (§28). The heading-prefix filter is not, because it
        matches a JSON list structurally and that belongs in Python.
        """
        statement = (
            sa.select(KnowledgeChunkRow)
            .join(KnowledgeChunkRow.document)
            .options(
                selectinload(KnowledgeChunkRow.document),
                selectinload(KnowledgeChunkRow.embedding),
            )
            .order_by(
                KnowledgeDocumentRow.relative_path, KnowledgeChunkRow.chunk_index
            )
        )
        if category is not None:
            statement = statement.where(
                sa.func.lower(KnowledgeDocumentRow.category) == category.strip().lower()
            )
        if source_path is not None:
            wanted = source_path.strip().replace("\\", "/").lower()
            statement = statement.where(
                sa.func.lower(KnowledgeDocumentRow.relative_path) == wanted
            )
        return list(await self._session.scalars(statement))

    async def all_chunks(self) -> list[KnowledgeChunkRow]:
        rows = await self._session.scalars(
            sa.select(KnowledgeChunkRow)
            .options(selectinload(KnowledgeChunkRow.embedding))
            .order_by(KnowledgeChunkRow.chunk_id)
        )
        return list(rows)

    async def get_chunk(self, chunk_id: str) -> KnowledgeChunkRow | None:
        """One chunk with its vector and its document already loaded.

        Both eagerly, because a lazy load on an async session raises rather
        than quietly issuing a query — and every caller of this wants at least
        one of them.
        """
        return await self._session.scalar(
            sa.select(KnowledgeChunkRow)
            .options(
                selectinload(KnowledgeChunkRow.embedding),
                selectinload(KnowledgeChunkRow.document),
            )
            .where(KnowledgeChunkRow.chunk_id == chunk_id)
        )

    async def add_chunk(
        self, document_id: uuid.UUID, chunk: KnowledgeChunk
    ) -> KnowledgeChunkRow:
        row = KnowledgeChunkRow(
            chunk_id=chunk.chunk_id,
            document_id=document_id,
            **_chunk_columns(chunk),
        )
        self._session.add(row)
        await self._session.flush()
        return row

    async def update_chunk(
        self, row: KnowledgeChunkRow, chunk: KnowledgeChunk
    ) -> KnowledgeChunkRow:
        for column, value in _chunk_columns(chunk).items():
            setattr(row, column, value)
        return row

    async def delete_chunk(self, row: KnowledgeChunkRow) -> None:
        await self._session.delete(row)

    async def count_chunks(self) -> int:
        return int(
            await self._session.scalar(
                sa.select(sa.func.count()).select_from(KnowledgeChunkRow)
            )
            or 0
        )

    async def count_documents(self) -> int:
        return int(
            await self._session.scalar(
                sa.select(sa.func.count()).select_from(KnowledgeDocumentRow)
            )
            or 0
        )

    # -- routing ------------------------------------------------------------

    async def index_signature(self) -> tuple[int, object]:
        """Chunk count and newest chunk update: changes whenever a sync does.

        One aggregate query, so capability routing can tell whether its cached
        vocabulary is still current without reading any chunk text.
        """
        row = (
            await self._session.execute(
                sa.select(
                    sa.func.count(KnowledgeChunkRow.id),
                    sa.func.max(KnowledgeChunkRow.updated_at),
                )
            )
        ).one()
        return int(row[0] or 0), row[1]

    async def routing_rows(self) -> list[tuple[str, str, str, list, str]]:
        """`(relative_path, stem, category, heading_path, content)` per chunk.

        Columns only — no vectors are loaded, because routing never compares
        embeddings.
        """
        result = await self._session.execute(
            sa.select(
                KnowledgeDocumentRow.relative_path,
                KnowledgeDocumentRow.stem,
                KnowledgeDocumentRow.category,
                KnowledgeChunkRow.heading_path,
                KnowledgeChunkRow.content,
            )
            .join(KnowledgeChunkRow.document)
            .order_by(KnowledgeDocumentRow.relative_path, KnowledgeChunkRow.chunk_index)
        )
        return [tuple(row) for row in result.all()]

    # -- embeddings ---------------------------------------------------------

    async def embeddings_for(
        self, chunk_ids: list[uuid.UUID]
    ) -> dict[uuid.UUID, KnowledgeEmbedding]:
        """Existing vectors for these chunks, whatever space they are in.

        Deliberately unfiltered by provider or model. The sync needs to see an
        incompatible vector in order to replace it; filtering it out here
        would make it invisible and leave the row behind forever.
        """
        if not chunk_ids:
            return {}
        rows = await self._session.scalars(
            sa.select(KnowledgeEmbedding).where(
                KnowledgeEmbedding.knowledge_chunk_id.in_(chunk_ids)
            )
        )
        return {row.knowledge_chunk_id: row for row in rows}

    async def store_embedding(
        self,
        *,
        chunk_row: KnowledgeChunkRow,
        provider: str,
        model: str,
        dimensions: int,
        embedding: bytes,
        content_hash: str,
        embedded_at: datetime | None = None,
    ) -> KnowledgeEmbedding:
        """Insert or replace the vector for one chunk.

        Replace rather than accumulate: a chunk has exactly one current
        vector, and keeping old ones would grow the table without ever giving
        anyone a reason to read them.
        """
        existing = await self._session.scalar(
            sa.select(KnowledgeEmbedding).where(
                KnowledgeEmbedding.knowledge_chunk_id == chunk_row.id
            )
        )
        stamp = embedded_at or utcnow()

        if existing is None:
            row = KnowledgeEmbedding(
                knowledge_chunk_id=chunk_row.id,
                provider=provider,
                model=model,
                dimensions=dimensions,
                embedding=embedding,
                content_hash=content_hash,
                embedded_at=stamp,
            )
            self._session.add(row)
            return row

        existing.provider = provider
        existing.model = model
        existing.dimensions = dimensions
        existing.embedding = embedding
        existing.content_hash = content_hash
        existing.embedded_at = stamp
        return existing

    async def all_embeddings(self) -> list[KnowledgeEmbedding]:
        rows = await self._session.scalars(sa.select(KnowledgeEmbedding))
        return list(rows)

    async def count_embeddings(self) -> int:
        return int(
            await self._session.scalar(
                sa.select(sa.func.count()).select_from(KnowledgeEmbedding)
            )
            or 0
        )

    async def delete_all_embeddings(self) -> int:
        """Drop every knowledge vector, keeping documents and chunks.

        What `--reembed` needs: the structure is still correct, only the
        vector space has changed.
        """
        result = await self._session.execute(sa.delete(KnowledgeEmbedding))
        return int(result.rowcount or 0)

    async def delete_everything(self) -> int:
        """Empty the whole index. Chunks and vectors follow by cascade."""
        result = await self._session.execute(sa.delete(KnowledgeDocumentRow))
        return int(result.rowcount or 0)


def _chunk_columns(chunk: KnowledgeChunk) -> dict[str, object]:
    """The mutable columns of a chunk row, from the chunk as parsed.

    One definition shared by insert and update, so a column added to the
    schema cannot be populated on creation and then quietly skipped on every
    subsequent edit.

    `contextual_content` is materialised here rather than left derived: this
    is the exact string the provider is asked to embed, and storing it is what
    lets a later change to the derivation be detected instead of silently
    invalidating every vector.
    """
    return {
        "chunk_index": chunk.chunk_index,
        "heading_path": list(chunk.heading_path),
        "heading_trail": chunk.heading_trail,
        "content": chunk.content,
        "contextual_content": chunk.contextual_content,
        "chunk_hash": chunk.chunk_hash,
        "document_hash": chunk.document_hash,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "token_estimate": chunk.token_estimate,
        "is_split": chunk.is_split,
        "is_oversized": chunk.is_oversized,
    }
