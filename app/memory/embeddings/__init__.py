"""Semantic memory: embedding providers, storage and vector maths."""

from app.memory.embeddings.provider import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    FakeEmbeddingProvider,
    NullEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    build_embedding_provider,
    content_hash,
)
from app.memory.embeddings.service import EmbeddingDiagnostics, EmbeddingService
from app.memory.embeddings.vectors import cosine_similarity, normalize, pack, unpack

__all__ = [
    "EmbeddingDiagnostics",
    "EmbeddingModelInfo",
    "EmbeddingProvider",
    "EmbeddingService",
    "FakeEmbeddingProvider",
    "NullEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "build_embedding_provider",
    "content_hash",
    "cosine_similarity",
    "normalize",
    "pack",
    "unpack",
]
