"""Vector packing and similarity.

Storage format
--------------
Vectors are stored as packed little-endian ``float32`` in a BLOB.

The alternative was JSON. For the 768-dimension vectors this project uses,
JSON costs roughly 15 KB per memory against 3 KB packed — five times the
space, plus a parse on every read, and it still cannot be queried usefully in
SQL. Packed floats are exact, compact and portable: SQLite stores them as
BLOB and PostgreSQL as BYTEA with no code change.

The tradeoff is that the database cannot compute similarity itself, so ranking
happens in Python. At personal scale (hundreds of memories, not millions) that
is a few milliseconds. If the collection ever outgrows that, the upgrade path
is a real vector index behind the same retriever protocol — the storage format
does not have to change first.
"""

from __future__ import annotations

import array
import math

from app.exceptions import InvalidInputError

# float32 rather than float64: embedding models emit far less precision than
# a double carries, so the extra 8 bytes per dimension buy nothing.
_TYPECODE = "f"
_BYTES_PER_VALUE = 4


def pack(vector: list[float]) -> bytes:
    """Serialise a vector to little-endian float32 bytes."""
    values = array.array(_TYPECODE, vector)
    # Byte order is fixed explicitly so a database file stays readable if it
    # is ever moved to a big-endian machine.
    if array.array(_TYPECODE, [1.0]).tobytes() != _LITTLE_ENDIAN_ONE:
        values.byteswap()
    return values.tobytes()


def unpack(blob: bytes) -> list[float]:
    """Deserialise packed float32 bytes back into a vector."""
    if len(blob) % _BYTES_PER_VALUE:
        raise ValueError("embedding blob length is not a multiple of 4")
    values = array.array(_TYPECODE)
    values.frombytes(blob)
    if array.array(_TYPECODE, [1.0]).tobytes() != _LITTLE_ENDIAN_ONE:
        values.byteswap()
    return list(values)


_LITTLE_ENDIAN_ONE = b"\x00\x00\x80\x3f"


def normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit length.

    Required, not cosmetic. Gemini returns unit vectors at full width, but a
    request for reduced dimensions truncates them, and a truncated unit vector
    is no longer unit (measured at roughly 0.586 for 768 of 3072 dimensions).
    Skipping this step would make every dot product silently too small.
    """
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0.0:
        return list(vector)
    return [value / magnitude for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Cosine similarity, in -1.0 to 1.0.

    Both inputs are expected to be unit length, so this is a dot product. The
    magnitudes are divided out anyway: it costs little and makes the function
    correct for any caller.
    """
    if not left or not right or len(left) != len(right):
        return 0.0

    dot = 0.0
    left_magnitude = 0.0
    right_magnitude = 0.0
    # Lengths are checked above, so strict= only documents that intent.
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_magnitude += a * a
        right_magnitude += b * b

    if left_magnitude == 0.0 or right_magnitude == 0.0:
        return 0.0
    return dot / math.sqrt(left_magnitude * right_magnitude)


def validate(vector: list[float], *, expected_dimensions: int | None = None) -> list[float]:
    """Reject malformed provider output before it reaches the database.

    A NaN would poison every comparison it takes part in, and silently: NaN
    propagates through arithmetic and compares false against everything, so a
    single bad vector would quietly break ranking rather than fail loudly.
    """
    if not vector:
        raise InvalidInputError(
            "The embedding provider returned an empty vector.",
            detail="empty embedding",
        )
    if expected_dimensions is not None and len(vector) != expected_dimensions:
        raise InvalidInputError(
            "The embedding provider returned an unexpected vector size.",
            detail=f"expected {expected_dimensions} dimensions, got {len(vector)}",
        )
    for value in vector:
        if not math.isfinite(value):
            raise InvalidInputError(
                "The embedding provider returned a malformed vector.",
                detail="embedding contains NaN or infinity",
            )
    return vector
