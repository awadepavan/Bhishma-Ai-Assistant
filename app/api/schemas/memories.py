"""Memory and profile API models."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.memory.schemas import (
    MAX_CONTENT_LENGTH,
    MIN_CONTENT_LENGTH,
    MemoryCategory,
    MemorySource,
    MemoryStatus,
)


class MemoryCreate(BaseModel):
    content: str = Field(min_length=MIN_CONTENT_LENGTH, max_length=MAX_CONTENT_LENGTH)
    category: MemoryCategory
    importance: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("content")
    @classmethod
    def _strip(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("content must not be blank")
        return text


class MemoryCorrection(BaseModel):
    """A fact that changed in reality, not a wording fix.

    The distinction matters to the user, not just to the schema: `PATCH` is
    "I typed this wrong", correction is "this used to be true and now is
    not". The old statement is real history and is kept.
    """

    content: str = Field(min_length=MIN_CONTENT_LENGTH, max_length=MAX_CONTENT_LENGTH)
    category: MemoryCategory | None = None

    @field_validator("content")
    @classmethod
    def _strip(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("content must not be blank")
        return text


class MemoryUpdate(BaseModel):
    """Manual edit. Mutates in place, like editing a note.

    This is not a semantic correction: it does not supersede the old text or
    keep it as history. That distinction is deliberate and mirrors the CLI.
    """

    content: str | None = Field(
        default=None, min_length=MIN_CONTENT_LENGTH, max_length=MAX_CONTENT_LENGTH
    )
    category: MemoryCategory | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)


class MemoryResponse(BaseModel):
    """Includes the id: a management client needs it to edit or delete.

    Chat responses deliberately do not expose memory ids.
    """

    id: uuid.UUID
    category: MemoryCategory
    content: str
    importance: float
    confidence: float
    source: MemorySource
    status: MemoryStatus
    created_at: datetime
    updated_at: datetime

    # Set only on history views. Text rather than ids: a user reading their
    # own memory history wants the wording, and exposing internal identifiers
    # in a normal response invites clients to depend on them.
    replaced_by: str | None = Field(
        default=None, description="Wording of the memory that replaced this one."
    )
    replaces: str | None = Field(
        default=None, description="Wording of the memory this one replaced."
    )


class MemoryCorrectionResponse(BaseModel):
    """Both halves of a correction, so a client can update two lists at once."""

    memory: MemoryResponse
    superseded: MemoryResponse | None = None


class MemoryCreateResponse(BaseModel):
    memory: MemoryResponse | None = None
    action: str = Field(
        description="add, duplicate, update or ignore — deduplication may merge the input.",
        examples=["add"],
    )


class ClearMemoriesRequest(BaseModel):
    """Destructive, so an explicit confirmation is required in the body."""

    confirm: bool = Field(description="Must be true. Guards against accidental calls.")


class ClearMemoriesResponse(BaseModel):
    cleared: int
    conversations_deleted: bool = Field(
        default=False,
        description="Always false: clearing memory never touches conversation history.",
    )


class ProfileResponse(BaseModel):
    display_name: str | None = None
    occupation: str | None = None
    location: str | None = None


class ProfileUpdate(BaseModel):
    """Partial update. An explicitly-passed null clears that field."""

    display_name: str | None = Field(default=None, max_length=120)
    occupation: str | None = Field(default=None, max_length=160)
    location: str | None = Field(default=None, max_length=160)
