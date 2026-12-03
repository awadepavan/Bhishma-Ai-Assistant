"""Ranking knowledge chunks against a query.

Three signals, fused
--------------------
None of them is sufficient alone, and each fails in a way the others cover.

*Semantic* sees through paraphrase — "how do I prefer to learn?" and "learns
best from hands-on examples" share no words — but it cannot tell one named
thing from another, and it is hopeless at identifiers: every string of digits
looks alike to an embedding, so a query for property `35658` will happily
return `35662`.

*Lexical* has exactly the opposite profile. It keeps names, versions, paths
and framework names precise, and it scores zero on any question phrased
differently from the document.

*Metadata* is what the other two cannot see at all: that this chunk lives in
`projects/bhishma.md`, that it sits under a heading naming the thing asked
about, and that it is two tokens long rather than two hundred.

Cost
----
One embedding request per uncached query, and none at all in lexical mode.
Chunk vectors already exist and are never recomputed. Nothing here calls a
chat model — no LLM reranking, which would defeat the entire point of the
incremental index built in Step 4.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings, get_settings
from app.database.database import get_session_factory, session_scope
from app.database.models import KnowledgeChunkRow
from app.embeddings.provider import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    build_embedding_provider,
)
from app.embeddings.query import QueryEmbedder, QueryEmbeddingFailure
from app.embeddings.vectors import cosine_similarity, unpack
from app.exceptions import InvalidInputError
from app.knowledge.repository import KnowledgeIndexRepository
from app.knowledge.schemas import HEADING_SEPARATOR
from app.knowledge.text import (
    coverage,
    identifiers,
    longest_phrase_hit,
    words,
)

logger = logging.getLogger(__name__)

# --- lexical composition ---------------------------------------------------
#
# Within the lexical signal only. These decide how a match on a heading
# compares to a match in the body, and they sum to 1.0 so the result still
# reads as "how well does this text answer the query, 0 to 1".
#
# The heading outweighs the body because a heading is the author's own summary
# of what a section is about — "Bhishma AI Assistant > Technologies" answers
# "what technologies does Bhishma use?" more directly than a paragraph that
# happens to mention one of them.
LEXICAL_HEADING = 0.45
LEXICAL_BODY = 0.35
LEXICAL_SOURCE = 0.20

# Added on top, then clamped. An exact identifier hit is the strongest signal
# in this module: if a query names `gemini-embedding-001` and a chunk contains
# it, no amount of semantic plausibility elsewhere should outrank that.
IDENTIFIER_BOOST = 0.45
# A contiguous phrase is weaker evidence than an exact identifier but stronger
# than the same words scattered apart. Scaled by how much of the query matched
# as one unit.
PHRASE_BOOST = 0.20

# --- metadata composition --------------------------------------------------
METADATA_NAME = 0.40      # query words appearing in the file name or path
METADATA_CATEGORY = 0.15  # ...and in the folder that categorises it
METADATA_DEPTH = 0.10     # a deep heading is more specific. Weakly (§17).
METADATA_QUALITY = 0.35   # is there enough text here to be an answer?

# A chunk reaches full quality credit at this many tokens. Above it, more text
# is not more useful; below it, the chunk is a fragment.
QUALITY_FULL_TOKENS = 40
# ...but never zero. A two-token chunk under a heading that exactly answers
# the question is a legitimate result, and zeroing quality would let the
# length signal veto it (§16).
QUALITY_FLOOR = 0.25

# Heading depth is capped here before scaling, so an H5 is not treated as
# meaningfully more specific than an H3.
DEPTH_SATURATION = 3

# What a chunk with no usable vector keeps after its weights are renormalised.
#
# The alternative was scoring its semantic component as zero, which is worse
# than it sounds: with semantic carrying the largest weight, a chunk that is a
# perfect lexical match but happens to be unembedded would lose to a mediocre
# embedded one. Renormalising keeps it competitive; the discount is honest
# about the fact that there is genuinely less evidence for it.
UNEMBEDDED_CONFIDENCE = 0.9

# Longer than any real question, short enough that a pasted document is
# refused rather than embedded.
MAX_QUERY_CHARS = 1000


class KnowledgeSearchResult(BaseModel):
    """One ranked chunk.

    Frozen, and carrying its own source metadata, so a caller can cite a
    result without a second lookup. Never carries the vector: a blob is not
    something any consumer of a search result can use.
    """

    model_config = {"frozen": True}

    chunk_id: str
    source_path: str
    category: str
    document_name: str

    heading_path: tuple[str, ...] = ()
    heading_trail: str = ""

    content: str
    contextual_content: str

    start_line: int | None = None
    end_line: int | None = None
    token_estimate: int = 0

    score: float = Field(ge=0.0, le=1.0)

    # The breakdown behind the score. Kept for diagnostics and tuning: when a
    # ranking looks wrong, "which signal caused this?" is the only useful
    # question, and a single fused number cannot answer it. Never shown to a
    # user and never sent to the model.
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    metadata_score: float = 0.0
    semantic_available: bool = False
    matched_identifiers: tuple[str, ...] = ()

    def breakdown(self) -> str:
        """The per-signal report, for a debug view."""
        semantic = (
            f"{self.semantic_score:.2f}" if self.semantic_available else "unavailable"
        )
        return (
            f"semantic {semantic}  lexical {self.lexical_score:.2f}  "
            f"metadata {self.metadata_score:.2f}  final {self.score:.2f}"
        )

    def cite(self) -> str:
        """A one-line citation. Metadata only, never the body."""
        where = self.heading_trail or "(no heading)"
        lines = (
            f" lines {self.start_line}-{self.end_line}"
            if self.start_line is not None
            else ""
        )
        return f"{self.source_path} — {where}{lines}"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<KnowledgeSearchResult {self.source_path} {self.score:.3f}>"


@dataclass
class KnowledgeSearchDiagnostics:
    """What one search did. Counts and identifiers; never content, never keys."""

    mode: str = "hybrid"
    candidates_considered: int = 0
    results_returned: int = 0

    semantic_available: bool = False
    semantic_failure: QueryEmbeddingFailure | None = None
    query_embedding_requests: int = 0
    query_embedding_cached: bool = False

    embedding_provider: str = "none"
    embedding_model: str = "none"
    embedding_dimensions: int = 0

    chunks_with_vectors: int = 0
    missing_embeddings: int = 0
    incompatible_embeddings: int = 0
    malformed_embeddings: int = 0

    filters: dict[str, str] = field(default_factory=dict)

    # §64. Local ranking is separated from the round trip deliberately: they
    # differ by two orders of magnitude, and a combined number would hide the
    # only part of this that is under our control.
    local_ranking_ms: float = 0.0
    query_embedding_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.local_ranking_ms + self.query_embedding_ms

    def render(self) -> str:
        lines = [
            f"Mode:                  {self.mode}",
            f"Candidates considered: {self.candidates_considered}",
            f"Results returned:      {self.results_returned}",
            f"Semantic available:    {'yes' if self.semantic_available else 'no'}",
        ]
        if self.semantic_failure is not None:
            lines.append(f"Semantic failure:      {self.semantic_failure.value}")
        lines += [
            f"Query embeddings:      {self.query_embedding_requests}"
            + (" (cached)" if self.query_embedding_cached else ""),
            # The model's identity, never the key that reaches it.
            f"Embedding model:       {self.embedding_provider}/{self.embedding_model}"
            f" ({self.embedding_dimensions}d)",
            f"Chunks with vectors:   {self.chunks_with_vectors}",
        ]
        if self.missing_embeddings:
            lines.append(f"Missing vectors:       {self.missing_embeddings}")
        if self.incompatible_embeddings:
            lines.append(f"Incompatible vectors:  {self.incompatible_embeddings}")
        if self.malformed_embeddings:
            lines.append(f"Malformed vectors:     {self.malformed_embeddings}")
        if self.filters:
            applied = ", ".join(f"{key}={value}" for key, value in self.filters.items())
            lines.append(f"Filters:               {applied}")
        lines += [
            f"Local ranking:         {self.local_ranking_ms:.1f} ms",
            f"Query embedding:       {self.query_embedding_ms:.1f} ms",
            f"Total:                 {self.total_ms:.1f} ms",
        ]
        return "\n".join(lines)

    def log_fields(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "candidates": self.candidates_considered,
            "returned": self.results_returned,
            "semantic_available": self.semantic_available,
            "query_embeddings": self.query_embedding_requests,
            "missing_vectors": self.missing_embeddings,
        }


@dataclass(frozen=True, slots=True)
class _Signals:
    """The three components for one chunk, before weighting."""

    semantic: float
    lexical: float
    metadata: float
    has_vector: bool
    matched: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Query:
    """A query, tokenised once and reused across every candidate."""

    raw: str
    key: str
    words: list[str]
    word_set: set[str]
    identifiers: set[str]

    @property
    def empty(self) -> bool:
        return not self.words and not self.identifiers


def prepare_query(query: str) -> _Query:
    """Validate and tokenise a query. Raises on anything unusable."""
    text = (query or "").strip()
    if not text:
        raise InvalidInputError(
            "Please enter something to search for.", detail="empty knowledge query"
        )
    if len(text) > MAX_QUERY_CHARS:
        raise InvalidInputError(
            f"That search is too long. Please keep it under {MAX_QUERY_CHARS} characters.",
            detail=f"query length {len(text)}",
        )
    ordered = words(text)
    return _Query(
        raw=text,
        # The cache key. Folding here rather than on the raw text means
        # "FastAPI" and "fastapi " are one question and cost one request.
        key=" ".join(ordered) or text.casefold(),
        words=ordered,
        word_set=set(ordered),
        identifiers=identifiers(text),
    )


def lexical_score(query: _Query, chunk: KnowledgeChunkRow) -> tuple[float, tuple[str, ...]]:
    """How well this chunk's text answers the query, 0.0-1.0.

    Returns the score and the identifiers that matched exactly, which is the
    single most useful thing to see when a ranking surprises you.
    """
    heading_words = words(chunk.heading_trail)
    body_words = words(chunk.content)
    source_text = f"{chunk.document.stem} {chunk.document.relative_path} {chunk.document.category}"
    source_words = words(source_text)

    score = (
        LEXICAL_HEADING * coverage(query.word_set, set(heading_words))
        + LEXICAL_BODY * coverage(query.word_set, set(body_words))
        + LEXICAL_SOURCE * coverage(query.word_set, set(source_words))
    )

    # §52/§53: an exact identifier hit. Scaled by how many of the query's
    # identifiers were found, so naming two and matching one is worth less
    # than matching both.
    matched: tuple[str, ...] = ()
    if query.identifiers:
        present = identifiers(
            f"{chunk.heading_trail}\n{chunk.content}\n{source_text}"
        )
        hits = query.identifiers & present
        if hits:
            matched = tuple(sorted(hits))
            score += IDENTIFIER_BOOST * (len(hits) / len(query.identifiers))

    # §14: contiguous phrases beat scattered words.
    span = max(
        longest_phrase_hit(query.words, heading_words),
        longest_phrase_hit(query.words, body_words),
        longest_phrase_hit(query.words, source_words),
    )
    if span >= 2 and query.words:
        score += PHRASE_BOOST * min(1.0, span / len(query.words))

    return min(1.0, score), matched


def metadata_score(query: _Query, chunk: KnowledgeChunkRow) -> float:
    """Structural signals the text itself does not carry, 0.0-1.0."""
    name_tokens = set(words(chunk.document.stem)) | set(
        words(chunk.document.relative_path)
    )
    name = coverage(query.word_set, name_tokens)
    category = coverage(query.word_set, set(words(chunk.document.category)))

    depth = min(len(chunk.heading_path or []), DEPTH_SATURATION) / DEPTH_SATURATION

    # §16: mild, floored, and never able to veto a chunk on its own.
    quality = QUALITY_FLOOR + (1.0 - QUALITY_FLOOR) * min(
        1.0, chunk.token_estimate / QUALITY_FULL_TOKENS
    )

    return min(
        1.0,
        METADATA_NAME * name
        + METADATA_CATEGORY * category
        + METADATA_DEPTH * depth
        + METADATA_QUALITY * quality,
    )


def semantic_confidence(query: _Query, chunk: KnowledgeChunkRow) -> float:
    """How much to trust this chunk's semantic score, 0.0-1.0.

    Correcting a measured distortion, not adding a preference. The real index
    contains metadata-style sections — heading `Project Name`, body `Bhishma`,
    two tokens — and they score *higher* semantically than the richest
    paragraph in the same document: on `"Bhishma architecture"` the two-token
    chunk scored 0.85 against 0.49 for the section actually describing the
    architecture. That is short-text bias in the embedding. A chunk whose
    entire text is one word is trivially close to any query containing that
    word, and closeness is not relevance.

    The distortion lives in the semantic signal, so it is corrected there
    rather than by rebalancing the weights, which would cost paraphrase
    matching everywhere to fix one artefact.

    The escape hatch is the chunk's **own** heading — the last element of the
    path, not the inherited trail. §16 asks that a tiny chunk with a strong
    heading match stay useful, and that is exactly the difference between the
    two queries this has to separate:

        "What is the project name?"  -> own heading `Project Name` matches
                                        fully; trust the score, rank it first
        "What is Bhishma?"           -> own heading matches nothing; damp it,
                                        and `Purpose` wins as it should

    Using the trail instead would be useless: every chunk in the file inherits
    `Bhishma AI Assistant`, so every one of them would look like a heading hit.
    """
    length_confidence = QUALITY_FLOOR + (1.0 - QUALITY_FLOOR) * min(
        1.0, chunk.token_estimate / QUALITY_FULL_TOKENS
    )
    if length_confidence >= 1.0:
        return 1.0

    path = chunk.heading_path or []
    own_heading = str(path[-1]) if path else ""
    return max(length_confidence, coverage(query.word_set, set(words(own_heading))))


def fuse(
    signals: _Signals,
    *,
    semantic_weight: float,
    lexical_weight: float,
    metadata_weight: float,
    semantic_available: bool,
) -> float:
    """Combine the three signals into one 0-1 relevance score.

    Weights are renormalised rather than zeroed whenever the semantic
    component is missing — globally when the provider is unavailable (§19),
    and per chunk when that one chunk has no usable vector (§7). Leaving the
    weight as zero would subtract the same 0.55 from everything and sink the
    entire result set below the threshold, turning "embeddings are down" into
    "the knowledge base is empty".
    """
    if semantic_available and signals.has_vector:
        total = semantic_weight + lexical_weight + metadata_weight
        if total <= 0:
            return 0.0
        raw = (
            semantic_weight * signals.semantic
            + lexical_weight * signals.lexical
            + metadata_weight * signals.metadata
        ) / total
        return min(1.0, raw)

    remaining = lexical_weight + metadata_weight
    if remaining <= 0:
        return 0.0
    raw = (
        lexical_weight * signals.lexical + metadata_weight * signals.metadata
    ) / remaining
    # A chunk that is unembedded while its neighbours are not has genuinely
    # less evidence behind it, so it is discounted — but only when semantic
    # scoring was otherwise available. In lexical mode nothing has a vector
    # and there is nothing to discount against.
    if semantic_available:
        raw *= UNEMBEDDED_CONFIDENCE
    return min(1.0, raw)


class KnowledgeRetriever:
    """Ranks indexed chunks against a query. Generates nothing.

    Deliberately not part of `KnowledgeIndexService`: that spends quota to
    write the index, this reads it, and keeping them apart is what lets a
    search be tested without a sync and a sync without a provider.
    """

    def __init__(
        self,
        factory: async_sessionmaker | None = None,
        *,
        provider: EmbeddingProvider | None = None,
        settings: Settings | None = None,
        embedder: QueryEmbedder | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._factory = factory or get_session_factory(self._settings)
        provider = provider or build_embedding_provider(self._settings)
        self._embedder = embedder or QueryEmbedder(
            provider, cooldown_seconds=self._settings.embedding_cooldown_seconds
        )
        self.last_diagnostics = KnowledgeSearchDiagnostics()

    @property
    def info(self) -> EmbeddingModelInfo:
        return self._embedder.provider.info

    @property
    def semantic_enabled(self) -> bool:
        return self._embedder.enabled

    async def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        category: str | None = None,
        source_path: str | None = None,
        heading_prefix: tuple[str, ...] | None = None,
        semantic: bool = True,
        min_score: float | None = None,
    ) -> list[KnowledgeSearchResult]:
        """The most relevant chunks for a query, best first.

        `semantic=False` is the quota-free mode: it makes no request at all
        and ranks on lexical and metadata signals alone.
        """
        prepared = prepare_query(query)
        limit = self._resolve_limit(limit)
        threshold = (
            min_score if min_score is not None else self._settings.knowledge_min_relevance
        )

        diagnostics = KnowledgeSearchDiagnostics(
            mode="hybrid" if semantic else "lexical",
            embedding_provider=self.info.provider,
            embedding_model=self.info.model,
            embedding_dimensions=self.info.dimensions,
            filters=_describe_filters(category, source_path, heading_prefix),
        )

        async with session_scope(self._factory) as session:
            rows = await KnowledgeIndexRepository(session).candidates(
                category=category, source_path=source_path
            )
            # §27: the heading prefix matches a structured path, so it is
            # applied here rather than in SQL.
            if heading_prefix:
                rows = [row for row in rows if _under(row, heading_prefix)]
            diagnostics.candidates_considered = len(rows)

            if not rows:
                self.last_diagnostics = diagnostics
                return []

            query_vector = await self._query_vector(prepared, semantic, diagnostics)
            results = self._rank(prepared, rows, query_vector, diagnostics, threshold)

        # §21: ties are broken by source and position, never by whatever order
        # the database happened to return. Two runs of the same search must
        # produce the same list.
        results.sort(key=lambda item: (-item[0], item[1], item[2]))
        chosen = [result for _, _, _, result in results[:limit]]

        diagnostics.results_returned = len(chosen)
        self.last_diagnostics = diagnostics
        logger.debug("Knowledge search: %s", diagnostics.log_fields())
        return chosen

    def _resolve_limit(self, limit: int | None) -> int:
        if limit is None:
            return self._settings.knowledge_search_limit
        # Clamped rather than rejected: a caller asking for 500 wants "as many
        # as you have", and refusing the search would be unhelpful.
        return max(1, min(limit, self._settings.knowledge_search_max_limit))

    async def _query_vector(
        self,
        prepared: _Query,
        semantic: bool,
        diagnostics: KnowledgeSearchDiagnostics,
    ) -> list[float] | None:
        """One embedding request, or none, or a recorded reason for neither."""
        if not semantic:
            # §39: lexical mode must cost nothing. Not even a cache lookup
            # that could fall through to a request.
            return None

        started = time.perf_counter()
        embedded = await self._embedder.embed(prepared.raw, key=prepared.key)
        diagnostics.query_embedding_ms = (time.perf_counter() - started) * 1000
        diagnostics.query_embedding_requests = 1 if embedded.requested else 0
        diagnostics.query_embedding_cached = embedded.cached

        if not embedded.available:
            # §36: a failed embedding is a downgrade, not an error. The
            # lexical half of the search is still worth returning.
            diagnostics.semantic_failure = embedded.failure
            diagnostics.mode = "lexical (fallback)"
            return None

        diagnostics.semantic_available = True
        return embedded.vector

    def _rank(
        self,
        prepared: _Query,
        rows: list[KnowledgeChunkRow],
        query_vector: list[float] | None,
        diagnostics: KnowledgeSearchDiagnostics,
        threshold: float,
    ) -> list[tuple[float, str, int, KnowledgeSearchResult]]:
        """Score every candidate. Local, deterministic, no I/O."""
        started = time.perf_counter()
        info = self.info
        settings = self._settings

        scored: list[tuple[float, str, int, KnowledgeSearchResult]] = []
        for row in rows:
            lexical, matched = lexical_score(prepared, row)
            meta = metadata_score(prepared, row)

            semantic = 0.0
            vector = None
            if query_vector is not None:
                vector = self._vector_for(row, info, diagnostics)
            if vector is not None:
                # Unit vectors, so this is a dot product; `cosine_similarity`
                # divides the magnitudes out anyway, which costs little and
                # keeps the function correct for any caller.
                raw = cosine_similarity(query_vector, vector)
                # §9: never the raw cosine. On this model unrelated text still
                # scores about 0.5, so feeding it straight into a weighted sum
                # would call every chunk half relevant.
                #
                # §16/§50: and never undamped for a two-token chunk, which is
                # trivially close to any query naming the one word it contains.
                semantic = info.rescale(raw) * semantic_confidence(prepared, row)
                diagnostics.chunks_with_vectors += 1

            signals = _Signals(
                semantic=semantic,
                lexical=lexical,
                metadata=meta,
                has_vector=vector is not None,
                matched=matched,
            )
            score = fuse(
                signals,
                semantic_weight=settings.knowledge_weight_semantic,
                lexical_weight=settings.knowledge_weight_lexical,
                metadata_weight=settings.knowledge_weight_metadata,
                semantic_available=diagnostics.semantic_available,
            )
            # §23: returning nothing is better than returning something
            # unrelated. The signal gate is the load-bearing half of this:
            # without it, "how do I bake sourdough bread?" returns three
            # career chunks, because quality and depth alone clear the score
            # threshold for every chunk in the index.
            if max(lexical, semantic) < settings.knowledge_min_query_signal:
                continue
            if score < threshold:
                continue

            scored.append(
                (
                    round(score, 4),
                    row.document.relative_path,
                    row.chunk_index,
                    _to_result(row, score, signals, diagnostics.semantic_available),
                )
            )

        diagnostics.local_ranking_ms = (time.perf_counter() - started) * 1000
        return scored

    def _vector_for(
        self,
        row: KnowledgeChunkRow,
        info: EmbeddingModelInfo,
        diagnostics: KnowledgeSearchDiagnostics,
    ) -> list[float] | None:
        """This chunk's vector, if it is one we may compare against.

        Every rejection here is counted rather than silently dropped: a search
        that quietly lost half its corpus to a model change should be able to
        say so.
        """
        stored = row.embedding
        if stored is None:
            # §7: still eligible, on its lexical signal alone.
            diagnostics.missing_embeddings += 1
            return None

        # §35: a vector from another provider, model or width is not a worse
        # comparison, it is a meaningless one.
        if not stored.matches_space(info.provider, info.model, info.dimensions):
            diagnostics.incompatible_embeddings += 1
            return None

        try:
            vector = unpack(stored.embedding)
        except ValueError:
            # §34: one bad blob must not end the search.
            diagnostics.malformed_embeddings += 1
            logger.warning("Malformed knowledge vector for chunk %s", row.chunk_id[:12])
            return None

        if len(vector) != info.dimensions:
            diagnostics.malformed_embeddings += 1
            return None
        return vector


def _to_result(
    row: KnowledgeChunkRow,
    score: float,
    signals: _Signals,
    semantic_available: bool,
) -> KnowledgeSearchResult:
    return KnowledgeSearchResult(
        chunk_id=row.chunk_id,
        source_path=row.document.relative_path,
        category=row.document.category,
        document_name=row.document.stem,
        heading_path=tuple(row.heading_path or ()),
        heading_trail=row.heading_trail
        or HEADING_SEPARATOR.join(row.heading_path or ()),
        content=row.content,
        contextual_content=row.contextual_content,
        start_line=row.start_line,
        end_line=row.end_line,
        token_estimate=row.token_estimate,
        score=round(score, 4),
        semantic_score=round(signals.semantic, 4),
        lexical_score=round(signals.lexical, 4),
        metadata_score=round(signals.metadata, 4),
        semantic_available=semantic_available and signals.has_vector,
        matched_identifiers=signals.matched,
    )


def _under(row: KnowledgeChunkRow, prefix: tuple[str, ...]) -> bool:
    """Whether this chunk sits at or below a heading path.

    Case-insensitive, because a person typing a filter should not have to
    reproduce the author's capitalisation exactly.
    """
    path = [str(part).casefold() for part in (row.heading_path or [])]
    wanted = [part.casefold() for part in prefix]
    return path[: len(wanted)] == wanted


def _describe_filters(
    category: str | None,
    source_path: str | None,
    heading_prefix: tuple[str, ...] | None,
) -> dict[str, str]:
    applied: dict[str, str] = {}
    if category:
        applied["category"] = category
    if source_path:
        applied["source"] = source_path
    if heading_prefix:
        applied["heading"] = HEADING_SEPARATOR.join(heading_prefix)
    return applied
