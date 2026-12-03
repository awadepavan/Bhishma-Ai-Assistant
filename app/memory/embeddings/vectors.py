"""Vector packing and similarity.

Moved to `app/embeddings/vectors.py` in Step 4, when the knowledge index
became the second consumer of the same binary format. This module re-exports
those names so every Phase 8 import keeps working and the memory regression
tests keep testing the same code — there is only one implementation.
"""

from __future__ import annotations

from app.embeddings.vectors import (
    cosine_similarity,
    normalize,
    pack,
    unpack,
    validate,
)

__all__ = ["cosine_similarity", "normalize", "pack", "unpack", "validate"]
