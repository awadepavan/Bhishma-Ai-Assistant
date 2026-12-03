"""Embedding providers.

The memory subsystem depends on the `EmbeddingProvider` protocol and nothing
else, so switching from Gemini to OpenAI or to a local model is a
configuration change rather than a rewrite. This module is the only place that
knows an embedding vendor exists — the same boundary `providers/registry.py`
draws for chat.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.config import Settings, get_settings
from app.embeddings.vectors import normalize, validate
from app.exceptions import BhishmaError, ConfigurationError
from app.providers.errors import translate_provider_error
from app.providers.registry import build_client, resolve_provider_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbeddingModelInfo:
    """Identifies the vector space a set of embeddings belongs to.

    Stored alongside every embedding. Vectors from different providers, models
    or dimensions are not comparable, and mixing them silently produces
    nonsense rankings rather than an error — so the space is recorded and
    checked rather than assumed.
    """

    provider: str
    model: str
    dimensions: int
    # The cosine range this space actually produces, used to rescale a raw
    # similarity into a 0-1 relevance signal.
    #
    # This is a property of the embedding space, not a tunable: measured on
    # Gemini's model, unrelated sentences still score about 0.47 and a strong
    # match about 0.74. Feeding raw cosine into a weighted sum would treat
    # 0.47 as "half relevant" and compress every real distinction into the top
    # third of the range. Rescaling against the observed window restores the
    # separation the numbers actually contain.
    similarity_floor: float = 0.0
    similarity_ceiling: float = 1.0

    def rescale(self, cosine: float) -> float:
        """Map a raw cosine into 0-1 relevance for this space."""
        span = self.similarity_ceiling - self.similarity_floor
        if span <= 0:
            return max(0.0, min(1.0, cosine))
        return max(0.0, min(1.0, (cosine - self.similarity_floor) / span))

    def matches(self, provider: str, model: str, dimensions: int) -> bool:
        return (
            self.provider == provider
            and self.model == model
            and self.dimensions == dimensions
        )


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Turns text into vectors."""

    @property
    def info(self) -> EmbeddingModelInfo:
        """Which vector space this provider produces."""
        ...

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, returning one unit vector per input, in order."""
        ...


class OpenAICompatibleEmbeddingProvider:
    """Embeddings over any OpenAI-compatible `/embeddings` endpoint.

    Verified against Gemini's compatibility layer: batching works, and
    `dimensions` is honoured. Note that a reduced-dimension response is *not*
    unit length — Gemini truncates the full vector rather than re-projecting
    it — so every vector is normalised here before it leaves this class.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        config = resolve_provider_config(self._settings)

        resolved_model = model or config.embedding_model
        if not resolved_model:
            raise ConfigurationError(
                f"Provider {config.name!r} has no embedding model configured. "
                "Set EMBEDDING_MODEL, or EMBEDDING_PROVIDER=none to disable "
                "semantic memory."
            )

        self._client = build_client(config, self._settings)
        self._info = EmbeddingModelInfo(
            provider=config.name,
            model=resolved_model,
            dimensions=dimensions or self._settings.embedding_dimensions,
            # Measured against this project's evaluation corpus: unrelated
            # pairs sit near 0.47-0.53 and the best match near 0.74.
            similarity_floor=0.50,
            similarity_ceiling=0.80,
        )

    @property
    def info(self) -> EmbeddingModelInfo:
        return self._info

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            response = await self._client.embeddings.create(
                model=self._info.model,
                input=texts,
                dimensions=self._info.dimensions,
            )
        except Exception as exc:  # noqa: BLE001 - translated immediately below
            raise translate_provider_error(exc) from exc

        if len(response.data) != len(texts):
            raise BhishmaError(
                "The embedding provider returned an unexpected number of vectors.",
                detail=f"sent {len(texts)}, received {len(response.data)}",
            )

        # `data` is documented as ordered by index, and the pairing between a
        # memory and its vector should not rest on that alone: a mismatch would
        # attach the wrong vector to the wrong memory, which stays invisible
        # until retrieval quietly starts returning nonsense.
        #
        # Gemini's compatibility layer leaves `index` unset, so it can only be
        # used when the provider actually populates it. Where it does not,
        # response order is all there is.
        indexes = [getattr(item, "index", None) for item in response.data]
        ordered = (
            sorted(response.data, key=lambda item: item.index)
            if all(isinstance(index, int) for index in indexes)
            else list(response.data)
        )
        return [
            normalize(validate(list(item.embedding), expected_dimensions=self._info.dimensions))
            for item in ordered
        ]


# Words the fake provider ignores. Far smaller than the lexical stopword list,
# which strips "learning" and "prefers" — exactly the words that carry meaning
# for a semantic match.
_FAKE_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "am", "do", "does",
        "did", "to", "of", "in", "on", "at", "for", "with", "and", "or", "as",
        "by", "from", "that", "this", "it", "its", "i", "my", "me", "you",
        "your", "user", "what", "how", "should", "would", "can", "about",
    }
)

# A deliberately tiny synonym map, covering only the concepts this project's
# tests exercise. It is a stand-in for meaning, not a model of it: it exists so
# hybrid retrieval can be tested offline and deterministically. Whether the
# real embedding model understands a paraphrase is a live-verification
# question, and is checked there.
_CONCEPTS: dict[str, tuple[str, ...]] = {
    "learning": (
        "learn", "learns", "learning", "learned", "study", "studying",
        "studies", "teach", "teaching", "taught", "education", "framework",
        "course", "tutorial",
    ),
    "practical": (
        "practical", "hands", "handson", "example", "examples", "exercise",
        "exercises", "applied", "doing", "concrete",
    ),
    "outdoor": (
        "outdoor", "outdoors", "hiking", "hike", "walking", "nature",
        "trail", "trails", "activities", "activity",
    ),
    "building": (
        "build", "builds", "building", "built", "create", "creating",
        "assistant", "project", "projects", "developing",
    ),
    "brevity": (
        "concise", "short", "brief", "terse", "detailed", "length",
        "answers", "answer", "explanations", "explanation", "replies",
    ),
    "work": (
        "work", "works", "working", "job", "career", "developer",
        "engineer", "profession", "employed", "role",
    ),
    "language": (
        "python", "java", "rust", "javascript", "typescript", "go",
        "language", "languages",
    ),
}

_CONCEPT_OF: dict[str, str] = {
    word: concept for concept, words in _CONCEPTS.items() for word in words
}


class FakeEmbeddingProvider:
    """A deterministic provider for tests. Never touches the network.

    Vectors are derived from the words in the text, so two paraphrases that
    share vocabulary land close together and unrelated sentences do not. That
    is enough to exercise hybrid ranking, fallback and deduplication paths
    without a network call — but it is a stand-in for semantics, not a model,
    and tests that depend on genuine paraphrase understanding belong in the
    live suite.

    Deliberately not random: a test that passes or fails depending on a seed
    is worse than no test.
    """

    def __init__(self, *, dimensions: int = 64, model: str = "fake-embedding-001") -> None:
        # Bag-of-words vectors are orthogonal when no word is shared, so this
        # space genuinely spans 0 to 1 and needs no rescaling window.
        self._info = EmbeddingModelInfo(
            provider="fake",
            model=model,
            dimensions=dimensions,
            similarity_floor=0.0,
            similarity_ceiling=1.0,
        )
        self.calls = 0
        self.embedded_texts: list[str] = []

    @property
    def info(self) -> EmbeddingModelInfo:
        return self._info

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.calls += 1
        self.embedded_texts.extend(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        """A word vector with a small hand-built notion of related meaning.

        Each word contributes its own fixed direction, and words belonging to
        a shared concept additionally contribute that concept's direction.
        That second part is what lets "studying" and "learning" land close
        together, which is the whole behaviour semantic retrieval exists for —
        a pure bag of words could not express it, and a test suite built on
        one could not tell hybrid retrieval from lexical.

        The concept weight is larger than the per-word weight so paraphrases
        outrank incidental word overlap, matching the real model's behaviour
        in direction if not in detail.
        """
        from app.memory.normalization import normalize as normalize_text

        vector = [0.0] * self._info.dimensions
        tokens = [
            token
            for token in normalize_text(text).split()
            if token not in _FAKE_STOPWORDS and len(token) > 1
        ] or [text.strip().casefold()]

        for token in tokens:
            self._add(vector, token, weight=1.0)
            concept = _CONCEPT_OF.get(token)
            if concept is not None:
                self._add(vector, f"concept:{concept}", weight=4.0)

        if not any(vector):
            vector[0] = 1.0
        return normalize(vector)

    def _add(self, vector: list[float], token: str, *, weight: float) -> None:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        # Two buckets per token, so distinct words rarely collide entirely.
        for offset in (0, 4):
            index = int.from_bytes(digest[offset : offset + 4], "big") % self._info.dimensions
            sign = 1.0 if digest[offset + 8] % 2 == 0 else -1.0
            vector[index] += sign * weight


class NullEmbeddingProvider:
    """Refuses to embed. Models "semantic memory is switched off".

    Used when `EMBEDDING_PROVIDER=none`, and in tests that verify Bhishma
    still answers normally with no embeddings at all.
    """

    def __init__(self) -> None:
        self._info = EmbeddingModelInfo(provider="none", model="none", dimensions=0)

    @property
    def info(self) -> EmbeddingModelInfo:
        return self._info

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise ConfigurationError("Semantic memory is disabled (EMBEDDING_PROVIDER=none).")


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """The provider named by configuration."""
    settings = settings or get_settings()
    choice = settings.embedding_provider.strip().lower()

    if choice in {"none", "off", "disabled"}:
        return NullEmbeddingProvider()
    if choice == "fake":
        # Available deliberately: it makes a fully offline demo possible.
        return FakeEmbeddingProvider(dimensions=settings.embedding_dimensions)
    if choice in {"provider", "auto", "gemini", "openai", "custom"}:
        return OpenAICompatibleEmbeddingProvider(settings=settings)

    raise ConfigurationError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")


def content_hash(text: str) -> str:
    """Identifies the exact text an embedding was produced from.

    Compared before every write: if the hash is unchanged, the stored vector
    is still correct and no request is made. This is the main thing keeping
    embedding cost proportional to *changes* rather than to usage.
    """
    from app.memory.normalization import normalize as normalize_text

    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def is_unit(vector: list[float], *, tolerance: float = 1e-3) -> bool:
    """Whether a vector is unit length, within tolerance."""
    return math.isclose(
        math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=tolerance
    )
