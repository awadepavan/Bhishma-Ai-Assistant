"""Shared API schema pieces.

Public API models are deliberately separate from ORM models and from service
dataclasses. A column rename must not become a breaking API change.
"""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, Field

ItemT = TypeVar("ItemT")


class Page(BaseModel, Generic[ItemT]):
    """Offset pagination. Simple, and enough for a personal assistant."""

    items: list[ItemT]
    total: int = Field(description="Total rows matching the query, ignoring paging.")
    limit: int
    offset: int


class DeletedResponse(BaseModel):
    deleted: bool = True
