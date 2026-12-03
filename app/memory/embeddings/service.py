"""Embedding storage, caching and failure handling.

Cost model
----------
A memory is embedded when it is created and again only when its text changes,
detected by comparing a content hash. A query is embedded once per turn. Every
other retrieval reads vectors that already exist, so embedding cost tracks
*changes to memory*, not usage of it.

Failure model
-------------
Embeddings are an enhancement, never a dependency. If the provider is down,
out of quota, or switched off, every path here degrades to "no vector
available" and retrieval falls back to lexical matching. Nothing raises into a
user's turn.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Memory, MemoryEmbedding
from app.exceptions import BhishmaError, QuotaExceededError
from app.memory.embeddings.provider import (
    EmbeddingProvider,
    NullEmbeddingProvider,
    content_hash,
)
from app.memory.embeddings.vectors import pack, unpack
from app.memory.normalization import normalize

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingDiagnostics:
    """Counts only. Never vectors, never memory content."""

    query_embedding_calls: int = 0
    memory_embedding_calls: int = 0
    embedding_cache_hits: int = 0
    embedding_failures: int = 0
    retrieval_fallbacks: int = 0
    texts_embedded: int = 0

    def as_log_fields(self) -> dict[str, int]:
        return {
            "query_embeddings": self.query_embedding_calls,
            "memory_embeddings": self.memory_embedding_calls,
            "embedding_cache_hits": self.embedding_cache_hits,
            "embedding_failures": self.embedding_failures,
            "retrieval_fallbacks": self.retrieval_fallbacks,
        }


@dataclass
class _QueryCache:
    """A tiny bounded LRU for query vectors.

    Deliberately process-local and small. The realistic win is a user asking
    something twice in a session, or a turn that searches memory more than
    once; anything larger belongs to a cache server, and this project does not
    need one.
    """

    capacity: int = 128
    _entries: OrderedDict[str, list[float]] = field(default_factory=OrderedDict)

    def get(self, key: str) -> list[float] | None:
        vector = self._entries.get(key)
        if vector is not None:
            self._entries.move_to_end(key)
        return vector

    def put(self, key: str, vector: list[float]) -> None:
        self._entries[key] = vector
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()


class EmbeddingService:
    """Reads and writes memory vectors, and embeds queries."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        batch_size: int = 32,
        cooldown_seconds: float = 300.0,
        query_cache_size: int = 128,
    ) -> None:
        self._provider = provider
        self._batch_size = max(1, batch_size)
        self._cooldown_seconds = cooldown_seconds
        self._query_cache = _QueryCache(capacity=query_cache_size)
        # Set after a quota error so a whole conversation does not re-fail on
        # every turn against a limit that resets in hours.
        self._cooldown_until = 0.0
        self.diagnostics = EmbeddingDiagnostics()

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    @property
    def enabled(self) -> bool:
        """Whether semantic memory is configured at all."""
        return not isinstance(self._provider, NullEmbeddingProvider)

    @property
    def available(self) -> bool:
        """Whether an embedding request is worth attempting right now."""
        return self.enabled and time.monotonic() >= self._cooldown_until

    def _begin_cooldown(self) -> None:
        self._cooldown_until = time.monotonic() + self._cooldown_seconds
        logger.warning(
            "Embedding quota exhausted; pausing embeddings for %.0fs and "
            "falling back to lexical retrieval.",
            self._cooldown_seconds,
        )

    # -- embedding ----------------------------------------------------------

    async def _embed(self, texts: list[str]) -> list[list[float]] | None:
        """Embed a batch, or return None if embeddings are unavailable.

        Never raises. Every caller is on a path where the correct response to
        "no vectors" is to carry on without them.
        """
        if not texts or not self.available:
            return None
        try:
            vectors = await self._provider.embed(texts)
        except QuotaExceededError:
            self.diagnostics.embedding_failures += 1
            self._begin_cooldown()
            return None
        except (BhishmaError, asyncio.TimeoutError) as exc:
            self.diagnostics.embedding_failures += 1
            # Message only: a provider error body can carry request detail we
            # do not want in the log, and the vector itself is never logged.
            logger.warning("Embedding request failed: %s", type(exc).__name__)
            return None
        except Exception:  # noqa: BLE001 - an enhancement must never break a turn
            self.diagnostics.embedding_failures += 1
            logger.exception("Unexpected embedding failure")
            return None

        self.diagnostics.texts_embedded += len(texts)
        return vectors

    async def embed_query(self, query: str) -> list[float] | None:
        """Embed a search query, reusing the vector for a repeated query."""
        key = normalize(query)
        if not key:
            return None

        cached = self._query_cache.get(key)
        if cached is not None:
            self.diagnostics.embedding_cache_hits += 1
            return cached

        vectors = await self._embed([query])
        if not vectors:
            return None

        self.diagnostics.query_embedding_calls += 1
        self._query_cache.put(key, vectors[0])
        return vectors[0]

    async def embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        """Embed memory texts in provider-sized batches."""
        if not texts:
            return []
        results: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            chunk = texts[start : start + self._batch_size]
            vectors = await self._embed(chunk)
            if vectors is None:
                return None
            self.diagnostics.memory_embedding_calls += 1
            results.extend(vectors)
        return results

    # -- persistence --------------------------------------------------------

    async def load_vectors(
        self, session: AsyncSession, memory_ids: list[uuid.UUID]
    ) -> dict[uuid.UUID, list[float]]:
        """Current vectors for the given memories, in the active vector space.

        Embeddings from another provider, model or width are skipped rather
        than compared: a vector from a different space is not merely less
        accurate, it is meaningless, and mixing spaces produces confident
        nonsense.
        """
        if not memory_ids or not self.enabled:
            return {}

        info = self._provider.info
        rows = await session.scalars(
            sa.select(MemoryEmbedding).where(
                MemoryEmbedding.memory_id.in_(memory_ids),
                MemoryEmbedding.provider == info.provider,
                MemoryEmbedding.model == info.model,
                MemoryEmbedding.dimensions == info.dimensions,
            )
        )
        return {row.memory_id: unpack(row.embedding) for row in rows}

    async def store_vector(
        self,
        session: AsyncSession,
        *,
        memory_id: uuid.UUID,
        content: str,
        vector: list[float],
    ) -> None:
        """Insert or replace the vector for one memory."""
        info = self._provider.info
        existing = await session.scalar(
            sa.select(MemoryEmbedding).where(MemoryEmbedding.memory_id == memory_id)
        )
        digest = content_hash(content)

        if existing is None:
            session.add(
                MemoryEmbedding(
                    memory_id=memory_id,
                    provider=info.provider,
                    model=info.model,
                    dimensions=info.dimensions,
                    embedding=pack(vector),
                    content_hash=digest,
                )
            )
            return

        existing.provider = info.provider
        existing.model = info.model
        existing.dimensions = info.dimensions
        existing.embedding = pack(vector)
        existing.content_hash = digest

    async def is_current(
        self, session: AsyncSession, memory: Memory
    ) -> bool:
        """Whether the stored vector still matches this memory's text and space."""
        if not self.enabled:
            return False
        row = await session.scalar(
            sa.select(MemoryEmbedding).where(MemoryEmbedding.memory_id == memory.id)
        )
        if row is None:
            return False
        info = self._provider.info
        return row.matches_space(
            info.provider, info.model, info.dimensions
        ) and row.content_hash == content_hash(memory.content)

    async def stale_or_missing(
        self, session: AsyncSession, memories: list[Memory]
    ) -> list[Memory]:
        """Which of these memories need embedding.

        One query for the whole set rather than one per memory: a backfill
        over a few hundred memories should not become a few hundred round
        trips to the database before it makes a single request.
        """
        if not memories or not self.enabled:
            return []

        info = self._provider.info
        ids = [memory.id for memory in memories]
        rows = await session.scalars(
            sa.select(MemoryEmbedding).where(MemoryEmbedding.memory_id.in_(ids))
        )
        current = {
            row.memory_id: row
            for row in rows
            if row.matches_space(info.provider, info.model, info.dimensions)
        }

        needing: list[Memory] = []
        for memory in memories:
            row = current.get(memory.id)
            if row is None or row.content_hash != content_hash(memory.content):
                needing.append(memory)
            else:
                self.diagnostics.embedding_cache_hits += 1
        return needing
