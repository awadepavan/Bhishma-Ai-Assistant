"""Embedding infrastructure shared by every subsystem that needs vectors.

Extracted from `app/memory/embeddings/` in Step 4, when the knowledge index
became the second consumer. The trigger was `vectors.py`: byte-level float32
packing and the normalisation fix for Gemini's truncated vectors are subtle
enough that a second copy would eventually drift from the tested one.

Only genuinely shared pieces live here — the provider protocol, the provider
implementations, and vector maths. Storage services stay with the thing they
store, because `memory_embeddings` and `knowledge_embeddings` have different
lifecycles and different failure contracts: a missing memory vector must never
break a chat turn, while a missing knowledge vector is something an explicit
sync should report.

`app.memory.embeddings` re-exports these names, so Phase 8 imports continue to
work exactly as before.
"""

from app.embeddings.provider import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    FakeEmbeddingProvider,
    NullEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    build_embedding_provider,
    content_hash,
    is_unit,
)
from app.embeddings.vectors import (
    cosine_similarity,
    normalize,
    pack,
    unpack,
    validate,
)

__all__ = [
    "EmbeddingModelInfo",
    "EmbeddingProvider",
    "FakeEmbeddingProvider",
    "NullEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "build_embedding_provider",
    "content_hash",
    "cosine_similarity",
    "is_unit",
    "normalize",
    "pack",
    "unpack",
    "validate",
]
