"""Memory CRUD. Every route here is pure database work: no model requests."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query, status

from app.api.dependencies import Memories
from app.api.schemas.common import Page
from app.api.schemas.memories import (
    ClearMemoriesRequest,
    ClearMemoriesResponse,
    MemoryCorrection,
    MemoryCorrectionResponse,
    MemoryCreate,
    MemoryCreateResponse,
    MemoryResponse,
    MemoryUpdate,
)
from app.exceptions import InvalidInputError, NotFoundError
from app.memory.schemas import (
    MemoryCandidate,
    MemoryCategory,
    MemorySource,
    MemoryStatus,
)

router = APIRouter(prefix="/memories", tags=["Memories"])


def _to_response(
    view, *, replaced_by: str | None = None, replaces: str | None = None
) -> MemoryResponse:
    return MemoryResponse(
        id=view.id,
        category=view.category,
        content=view.content,
        importance=view.importance,
        confidence=view.confidence,
        source=view.source,
        status=view.status,
        created_at=view.created_at,
        updated_at=view.updated_at,
        replaced_by=replaced_by,
        replaces=replaces,
    )


@router.get("", response_model=Page[MemoryResponse], summary="List or search memories")
async def list_memories(
    memories: Memories,
    category: MemoryCategory | None = Query(default=None),
    status_filter: MemoryStatus | None = Query(
        default=MemoryStatus.active,
        alias="status",
        description="Defaults to active. Pass another value to inspect history.",
    ),
    query: str | None = Query(default=None, max_length=500, description="Keyword search."),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[MemoryResponse]:
    if query:
        # Keyword search is local and scored; no model call.
        found = await memories.search(query, limit=limit, category=category)
        return Page[MemoryResponse](
            items=[_to_response(item) for item in found],
            total=len(found),
            limit=limit,
            offset=0,
        )

    # History views carry the wording either side of a supersession so the
    # management UI can say "replaced by ..." without a second round trip.
    rows = await memories.list_with_history(
        category=category, status=status_filter, limit=limit + offset
    )
    page = rows[offset : offset + limit]
    return Page[MemoryResponse](
        items=[
            _to_response(item, replaced_by=replaced_by, replaces=replaces)
            for item, replaced_by, replaces in page
        ],
        total=await memories.count(status=status_filter),
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=MemoryCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a memory by hand",
    description=(
        "Stored as an explicit, manually entered fact. The same deduplication "
        "as the agent path applies, so re-adding an existing fact reports "
        "`duplicate` rather than creating a second copy."
    ),
)
async def create_memory(payload: MemoryCreate, memories: Memories) -> MemoryCreateResponse:
    decision = await memories.remember(
        MemoryCandidate(
            content=payload.content,
            category=payload.category,
            source=MemorySource.manual_profile,
            importance=payload.importance,
        )
    )
    stored = (
        await memories.get(decision.memory_id) if decision.memory_id is not None else None
    )
    return MemoryCreateResponse(
        memory=_to_response(stored) if stored else None,
        action=decision.action.value,
    )


@router.get("/{memory_id}", response_model=MemoryResponse, summary="Get one memory")
async def get_memory(memory_id: uuid.UUID, memories: Memories) -> MemoryResponse:
    stored = await memories.get(memory_id)
    if stored is None:
        raise NotFoundError("That memory does not exist.")
    return _to_response(stored)


@router.patch(
    "/{memory_id}",
    response_model=MemoryResponse,
    summary="Edit a memory in place",
    description=(
        "A manual edit, equivalent to editing a note in the CLI: it changes the "
        "text without keeping the old version. This is not a semantic "
        "correction — the agent's correction path supersedes and preserves "
        "history instead."
    ),
)
async def update_memory(
    memory_id: uuid.UUID, payload: MemoryUpdate, memories: Memories
) -> MemoryResponse:
    if await memories.get(memory_id) is None:
        raise NotFoundError("That memory does not exist.")
    updated = await memories.update(
        memory_id,
        content=payload.content,
        category=payload.category,
        importance=payload.importance,
    )
    if updated is None:
        raise NotFoundError("That memory does not exist.")
    return _to_response(updated)


@router.post(
    "/{memory_id}/correct",
    response_model=MemoryCorrectionResponse,
    summary="Correct a fact that has changed",
    description=(
        "For information that changed in reality — a job, a current project. "
        "The old statement is kept as `superseded` history and linked to the "
        "new one, which becomes active.\n\n"
        "This is **not** `PATCH`. Use `PATCH` to fix a typo, where the "
        "previous wording is worth nothing; use this when the previous fact "
        "was true and no longer is.\n\n"
        "Both halves happen in one transaction, and it costs no model request."
    ),
)
async def correct_memory(
    memory_id: uuid.UUID, payload: MemoryCorrection, memories: Memories
) -> MemoryCorrectionResponse:
    # Ownership is checked before anything is written: another user's memory
    # is simply "not found", never a hint that it exists.
    if await memories.get(memory_id) is None:
        raise NotFoundError("That memory does not exist.")

    corrected = await memories.correct(
        memory_id, content=payload.content, category=payload.category
    )
    if corrected is None:
        raise NotFoundError("That memory does not exist.")

    superseded = await memories.get(memory_id)
    return MemoryCorrectionResponse(
        memory=_to_response(corrected, replaces=superseded.content if superseded else None),
        superseded=(
            _to_response(superseded, replaced_by=corrected.content)
            if superseded is not None and superseded.id != corrected.id
            else None
        ),
    )


@router.delete(
    "/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Forget a memory",
    description=(
        "Soft delete by default: the memory stops influencing answers but is "
        "recoverable. Pass `permanent=true` to remove the row entirely."
    ),
)
async def delete_memory(
    memory_id: uuid.UUID,
    memories: Memories,
    permanent: bool = Query(default=False),
) -> None:
    if await memories.get(memory_id) is None:
        raise NotFoundError("That memory does not exist.")
    await memories.forget(memory_id, hard=permanent)


@router.delete(
    "",
    response_model=ClearMemoriesResponse,
    summary="Clear all memories and the profile",
    description=(
        "Requires `{\"confirm\": true}` in the body. Clears long-term memory "
        "and the structured profile. **Conversation history is not touched** — "
        "history and memory are different things."
    ),
)
async def clear_memories(
    payload: ClearMemoriesRequest, memories: Memories
) -> ClearMemoriesResponse:
    if not payload.confirm:
        # An explicit confirmation is the only guard on an irreversible action.
        raise InvalidInputError(
            "Set \"confirm\": true to clear all memories. Nothing was deleted."
        )
    cleared = await memories.clear_all()
    return ClearMemoriesResponse(cleared=cleared)
