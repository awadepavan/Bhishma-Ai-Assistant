"""Embedding a search query, cheaply and without ever raising.

Separate from `EmbeddingService` on purpose, though the two overlap. That one
serves memory retrieval, where a failed embedding is swallowed so a chat turn
still answers; this one serves knowledge search, where the caller needs to
*know* the semantic half was unavailable and why, so it can renormalise its
weights and say so in its diagnostics. Returning `None` for both "quota
exhausted" and "embeddings are switched off" would make those two indistinguishable
in a report whose whole purpose is to explain a ranking.

Never raises. Every caller here is on a path where the correct response to a
missing vector is to carry on with the signals that remain.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum

from app.embeddings.provider import EmbeddingProvider, NullEmbeddingProvider
from app.exceptions import BhishmaError, QuotaExceededError

logger = logging.getLogger(__name__)

# Small and process-local. The realistic win is a person trying the same query
# twice while tuning, or a debug session running an evaluation set — anything
# larger belongs to a cache server, and this project does not need one.
DEFAULT_CACHE_SIZE = 64

# After a quota error, stop trying for a while rather than re-failing on every
# subsequent query against a limit that resets in hours.
DEFAULT_COOLDOWN_SECONDS = 300.0


class QueryEmbeddingFailure(str, Enum):
    """Why a query has no vector. Reported, never shown to a user."""

    disabled = "embeddings_disabled"
    cooling_down = "cooling_down_after_quota"
    quota_exceeded = "provider_quota_exceeded"
    provider_error = "provider_error"
    empty_result = "provider_returned_nothing"


@dataclass(frozen=True, slots=True)
class QueryEmbedding:
    """A query vector, or the reason there is not one."""

    vector: list[float] | None = None
    failure: QueryEmbeddingFailure | None = None
    # Whether this cost a request. False for a cache hit and for every failure,
    # which is what makes "one request per uncached search" checkable.
    requested: bool = False
    cached: bool = False

    @property
    def available(self) -> bool:
        return self.vector is not None


class QueryEmbedder:
    """Turns a search query into a vector, at most once per distinct query."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        cache_size: int = DEFAULT_CACHE_SIZE,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        self._provider = provider
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._capacity = max(0, cache_size)
        self._cooldown_seconds = cooldown_seconds
        self._cooldown_until = 0.0
        self.requests = 0

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    @property
    def enabled(self) -> bool:
        """Whether embeddings are configured at all."""
        return not isinstance(self._provider, NullEmbeddingProvider)

    @property
    def available(self) -> bool:
        """Whether a request is worth attempting right now."""
        return self.enabled and time.monotonic() >= self._cooldown_until

    def clear(self) -> None:
        self._cache.clear()

    async def embed(self, query: str, *, key: str | None = None) -> QueryEmbedding:
        """The vector for a query, from cache when possible.

        `key` is the caller's normalised form of the query. Caching on the raw
        text would miss "FastAPI" against "fastapi " and spend a request to
        learn they are the same question.
        """
        if not self.enabled:
            return QueryEmbedding(failure=QueryEmbeddingFailure.disabled)

        cache_key = key if key is not None else query.strip().casefold()
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return QueryEmbedding(vector=cached, cached=True)

        if not self.available:
            return QueryEmbedding(failure=QueryEmbeddingFailure.cooling_down)

        self.requests += 1
        try:
            vectors = await self._provider.embed([query])
        except QuotaExceededError:
            self._begin_cooldown()
            return QueryEmbedding(
                failure=QueryEmbeddingFailure.quota_exceeded, requested=True
            )
        except (BhishmaError, asyncio.TimeoutError) as exc:
            # Type only. A provider error body can carry request detail that
            # has no business in a log.
            logger.warning("Query embedding failed: %s", type(exc).__name__)
            return QueryEmbedding(
                failure=QueryEmbeddingFailure.provider_error, requested=True
            )
        except Exception:  # noqa: BLE001 - search must survive any provider bug
            logger.exception("Unexpected query embedding failure")
            return QueryEmbedding(
                failure=QueryEmbeddingFailure.provider_error, requested=True
            )

        if not vectors or not vectors[0]:
            return QueryEmbedding(
                failure=QueryEmbeddingFailure.empty_result, requested=True
            )

        vector = vectors[0]
        self._remember(cache_key, vector)
        return QueryEmbedding(vector=vector, requested=True)

    def _remember(self, key: str, vector: list[float]) -> None:
        if self._capacity == 0:
            return
        self._cache[key] = vector
        self._cache.move_to_end(key)
        while len(self._cache) > self._capacity:
            self._cache.popitem(last=False)

    def _begin_cooldown(self) -> None:
        self._cooldown_until = time.monotonic() + self._cooldown_seconds
        logger.warning(
            "Embedding quota exhausted; knowledge search will be lexical for %.0fs.",
            self._cooldown_seconds,
        )
