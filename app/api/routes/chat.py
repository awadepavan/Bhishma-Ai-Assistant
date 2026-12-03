"""Chat routes.

These handlers do no reasoning of their own: they resolve a conversation, call
`ChatService`, and translate the result into the public schema.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from app.api.dependencies import AppSettings, Chat, Conversations
from app.api.errors import code_for
from app.api.schemas.chat import (
    ChatRequest,
    ChatResponse,
    MemoryActionResponse,
    TurnDiagnosticsResponse,
)
from app.api.sse import (
    ConversationEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    MemoryEvent,
    StatusEvent,
    encode_sse,
    sse_headers,
)
from app.database.base import utcnow
from app.exceptions import BhishmaError
from app.services.chat_service import ChatService, ChatTurn
from app.services.conversation_service import ConversationService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


async def _resolve_conversation(
    conversations: ConversationService, conversation_id: uuid.UUID | None
) -> uuid.UUID:
    """Existing conversation, or a new one. Raises 404 for someone else's."""
    if conversation_id is None:
        return (await conversations.create()).id
    # Scoped to the caller, so another user's id is simply "not found".
    await conversations.get(conversation_id)
    return conversation_id


def _diagnostics(turn: ChatTurn) -> TurnDiagnosticsResponse | None:
    if turn.diagnostics is None:
        return None
    return TurnDiagnosticsResponse(
        memories_injected=turn.diagnostics.preloaded_memories,
        memory_tool_calls=turn.diagnostics.tool_calls,
        tool_cache_hits=turn.diagnostics.search_cache_hits,
        history_items_total=turn.diagnostics.history_items_total,
        history_items_used=turn.diagnostics.history_items_used,
        retrieval_mode=turn.diagnostics.retrieval_mode,
        semantic_candidates=turn.diagnostics.semantic_candidates,
        lexical_candidates=turn.diagnostics.lexical_candidates,
        merged_candidates=turn.diagnostics.merged_candidates,
        retrieval_fell_back=turn.diagnostics.retrieval_fell_back,
        query_embedding_calls=turn.diagnostics.query_embedding_calls,
        embedding_cache_hits=turn.diagnostics.embedding_cache_hits,
        in_scope=not turn.diagnostics.scope_blocked,
        used_direct_llm="direct_llm" in turn.diagnostics.capabilities,
        used_memory="memory" in turn.diagnostics.capabilities,
        used_rag="rag" in turn.diagnostics.capabilities,
        used_tools="tools" in turn.diagnostics.capabilities,
        knowledge_chunks_injected=turn.diagnostics.knowledge_chunks_injected,
        external_tool_calls=turn.diagnostics.external_tool_calls,
        unavailable_tool_count=len(turn.diagnostics.tools_unavailable),
    )


@router.post(
    "",
    response_model=ChatResponse,
    summary="Send a message and get the full reply",
    description=(
        "Runs one turn. Omit `conversation_id` to start a new conversation; "
        "the id of the new conversation is returned.\n\n"
        "Costs exactly one model request, the same as the CLI."
    ),
)
async def chat(
    request: ChatRequest,
    chat_service: Chat,
    conversations: Conversations,
    settings: AppSettings,
    debug: bool = Query(
        default=False,
        description="Include turn diagnostics. Ignored unless the server runs in debug mode.",
    ),
) -> ChatResponse:
    conversation_id = await _resolve_conversation(conversations, request.conversation_id)
    turn = await chat_service.send(conversation_id, request.message)

    return ChatResponse(
        conversation_id=turn.conversation_id,
        message_id=turn.message_id,
        response=turn.reply,
        created_at=utcnow(),
        title=turn.title,
        memory_action=(
            MemoryActionResponse(
                action=turn.memory_action.action, success=turn.memory_action.success
            )
            if turn.memory_action
            else None
        ),
        # Diagnostics require the server to opt in; a client cannot turn them on.
        diagnostics=_diagnostics(turn) if (debug and settings.debug_mode) else None,
    )


async def _event_stream(
    chat_service: ChatService,
    conversations: ConversationService,
    conversation_id: uuid.UUID,
    message: str,
    request: Request,
) -> AsyncIterator[str]:
    """Yield the SSE frames for one streamed turn.

    Once the first frame is sent the HTTP status is already committed, so every
    later failure is reported as an `error` event rather than a status code.
    """
    yield encode_sse("conversation", ConversationEvent(conversation_id=str(conversation_id)))

    # A long conversation occasionally pauses to update its summary before
    # answering. Saying so beats an idle cursor, and the check is two count
    # queries rather than a full history read, so the 29 turns out of 30 that
    # do not summarise pay almost nothing for it.
    try:
        if await chat_service.maintenance.looks_due(conversation_id):
            yield encode_sse("status", StatusEvent(state="preparing_context"))
    except BhishmaError:
        # Purely cosmetic; never worth failing a turn over.
        logger.debug("Could not determine summary state for %s", conversation_id)

    streamed_anything = False
    try:
        async for delta in chat_service.stream(conversation_id, message):
            if await request.is_disconnected():
                # Stop the run promptly; the session has already persisted
                # whatever items completed.
                logger.info("Client disconnected; cancelling stream for %s", conversation_id)
                return
            if delta:
                streamed_anything = True
                yield encode_sse("delta", DeltaEvent(text=delta))

        turn_memory = getattr(chat_service, "last_memory_action", None)
        if turn_memory is not None:
            yield encode_sse(
                "memory", MemoryEvent(action=turn_memory.action, success=turn_memory.success)
            )

        stored = await conversations.last_assistant_message(conversation_id)
        yield encode_sse(
            "done",
            DoneEvent(
                message_id=str(stored.id) if stored else None,
                conversation_id=str(conversation_id),
            ),
        )
    except BhishmaError as exc:
        logger.warning("Stream failed for %s: %s", conversation_id, exc.detail)
        yield encode_sse("error", ErrorEvent(code=code_for(exc), message=exc.user_message))
    except Exception:
        logger.exception("Unexpected stream failure for %s", conversation_id)
        yield encode_sse(
            "error",
            ErrorEvent(
                code="internal_error", message="Something went wrong. Please try again."
            ),
        )
    finally:
        # Nothing to release explicitly: every database session used by the run
        # is scoped to its own `session_scope` block and already closed. This
        # block exists so cancellation still unwinds through the generator.
        if not streamed_anything:
            logger.debug("Stream for %s produced no text", conversation_id)


@router.post(
    "/stream",
    summary="Send a message and stream the reply as server-sent events",
    description=(
        "Returns `text/event-stream`.\n\n"
        "```\n"
        'event: conversation\\ndata: {"conversation_id":"..."}\n\n'
        'event: status\\ndata: {"state":"preparing_context"}\n\n'
        'event: delta\\ndata: {"text":"Fast"}\n\n'
        'event: delta\\ndata: {"text":"API"}\n\n'
        'event: memory\\ndata: {"action":"remember","success":true}\n\n'
        'event: done\\ndata: {"message_id":"...","conversation_id":"..."}\n'
        "```\n\n"
        "`status` is optional and appears at most once, before any delta, on a "
        "turn that pauses to update a long conversation's summary. Clients may "
        "ignore it.\n\n"
        "A stream ends with exactly one `done` or one `error` event. Errors "
        "detected before the stream starts return a normal HTTP error instead; "
        "errors after it starts arrive as an `error` event, because the status "
        "code has already been sent.\n\n"
        "Costs exactly one model request."
    ),
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def chat_stream(
    request: ChatRequest,
    http_request: Request,
    chat_service: Chat,
    conversations: Conversations,
) -> StreamingResponse:
    # Resolved before streaming starts, so a bad conversation id is a clean 404.
    conversation_id = await _resolve_conversation(conversations, request.conversation_id)

    return StreamingResponse(
        _event_stream(
            chat_service, conversations, conversation_id, request.message, http_request
        ),
        media_type="text/event-stream",
        headers=sse_headers(),
    )
