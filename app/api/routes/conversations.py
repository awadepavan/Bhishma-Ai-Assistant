"""Conversation CRUD. No model requests anywhere in this module."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query, status

from app.api.dependencies import Conversations, Maintenance
from app.api.schemas.common import Page
from app.api.schemas.conversations import (
    ConversationContextResponse,
    ConversationCreate,
    ConversationDecision,
    ConversationDetailResponse,
    ConversationResponse,
    ConversationSummaryResponse,
    ConversationUpdate,
    MessageResponse,
)

router = APIRouter(prefix="/conversations", tags=["Conversations"])


def _to_response(summary) -> ConversationResponse:
    return ConversationResponse(
        id=summary.id,
        title=summary.title,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
        archived=summary.archived,
        message_count=summary.message_count,
    )


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an empty conversation",
    description="Titles are derived locally from the first message; this costs no model request.",
)
async def create_conversation(
    conversations: Conversations, payload: ConversationCreate | None = None
) -> ConversationResponse:
    title = payload.title if payload else None
    return _to_response(await conversations.create(title=title))


@router.get(
    "",
    response_model=Page[ConversationResponse],
    summary="List conversations, most recently updated first",
)
async def list_conversations(
    conversations: Conversations,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    include_archived: bool = Query(default=False),
) -> Page[ConversationResponse]:
    # Message bodies are deliberately excluded from the list view.
    summaries = await conversations.list(
        limit=limit, offset=offset, include_archived=include_archived
    )
    total = await conversations.count(include_archived=include_archived)
    return Page[ConversationResponse](
        items=[_to_response(item) for item in summaries],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get a conversation with its messages",
)
async def get_conversation(
    conversation_id: uuid.UUID,
    conversations: Conversations,
    message_limit: int = Query(default=200, ge=1, le=500),
) -> ConversationDetailResponse:
    summary = await conversations.get(conversation_id)
    messages = await conversations.messages(conversation_id, limit=message_limit)
    return ConversationDetailResponse(
        **_to_response(summary).model_dump(),
        messages=[
            MessageResponse(
                id=message.id,
                role=message.role,
                content=message.content,
                created_at=message.created_at,
            )
            for message in messages
        ],
    )


@router.get(
    "/{conversation_id}/context",
    response_model=ConversationContextResponse,
    summary="What Bhishma remembers about this conversation",
    description=(
        "The conversation's own summary and local facts, for inspecting "
        "whether long-conversation context is being kept correctly. Reads "
        "stored rows only: it costs no model request, and it never triggers "
        "summarisation."
    ),
)
async def get_conversation_context(
    conversation_id: uuid.UUID,
    conversations: Conversations,
    maintenance: Maintenance,
) -> ConversationContextResponse:
    # 404s for an unknown or another user's conversation before reading
    # anything, exactly as every other conversation route does.
    summary_of = await conversations.get(conversation_id)

    stored = await maintenance.load(conversation_id)
    facts = await maintenance.facts(conversation_id)

    summary = None
    if stored is not None:
        data = stored.data
        summary = ConversationSummaryResponse(
            overview=data.overview,
            current_goal=data.current_goal,
            decisions=[
                ConversationDecision(subject=item.subject, state=item.state.value)
                for item in data.decisions
            ],
            constraints=data.constraints,
            important_facts=data.important_facts,
            unresolved_items=data.unresolved_items,
            covered_through_message=stored.covered_through_sequence,
            revision=stored.revision,
        )

    return ConversationContextResponse(
        conversation_id=conversation_id,
        summary=summary,
        facts=[fact.content for fact in facts],
        message_count=summary_of.message_count,
        summarised_message_count=stored.source_message_count if stored else 0,
    )


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
    summary="Rename a conversation",
)
async def rename_conversation(
    conversation_id: uuid.UUID, payload: ConversationUpdate, conversations: Conversations
) -> ConversationResponse:
    return _to_response(await conversations.rename(conversation_id, payload.title))


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation and its messages",
    description=(
        "Deletes the conversation, its raw messages, its summary and its "
        "conversation-local facts. Long-term memories learned during it are "
        "kept: memory outlives the conversation that produced it."
    ),
)
async def delete_conversation(
    conversation_id: uuid.UUID, conversations: Conversations
) -> None:
    # get() raises 404 for unknown or other-user conversations before deleting.
    await conversations.get(conversation_id)
    await conversations.delete(conversation_id)
