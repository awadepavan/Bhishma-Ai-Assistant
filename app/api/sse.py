"""Server-sent event encoding.

Bhishma's own event protocol, not the Agents SDK's. SDK event objects are
never forwarded to clients: the wire format is a public contract that must
survive an SDK upgrade.

Protocol:

    event: conversation   {"conversation_id": "..."}      once, first
    event: status         {"state": "preparing_context"}  zero or one
    event: delta          {"text": "..."}                 zero or more
    event: memory         {"action": "remember", ...}     zero or one
    event: done           {"message_id": "...", ...}      once, on success
    event: error          {"code": "...", "message": ...} once, terminal

Exactly one of `done` or `error` ends a stream.

`status` was added in Phase 9 and is optional: a client that ignores it
behaves exactly as before. It exists for the occasional turn that pauses to
update a long conversation's summary before answering, so the interface can
say something truthful instead of showing an idle cursor. It carries a state
name and nothing else — never which messages are being processed, never a
model name, never a count.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel

SSEEventName = Literal["conversation", "status", "delta", "memory", "done", "error"]


class ConversationEvent(BaseModel):
    conversation_id: str
    title: str | None = None


class StatusEvent(BaseModel):
    """A coarse phase name for a turn that will take a moment longer.

    Product vocabulary only. "preparing_context" is something a user can make
    sense of; "summarising messages 1-80 with gemini-3.5-flash-lite" tells
    them about the machinery instead of about their conversation.
    """

    state: Literal["preparing_context"]


class DeltaEvent(BaseModel):
    text: str


class MemoryEvent(BaseModel):
    """Coarse only: an action name and success. Never tool arguments."""

    action: str
    success: bool


class DoneEvent(BaseModel):
    message_id: str | None = None
    conversation_id: str


class ErrorEvent(BaseModel):
    code: str
    message: str


def encode_sse(event: SSEEventName, data: BaseModel | dict[str, Any]) -> str:
    """Format one SSE frame.

    JSON-encoding the payload solves the two things that break naive SSE:
    embedded newlines (which would end the frame early) and non-ASCII text.
    `ensure_ascii=False` keeps UTF-8 intact — the Windows encoding problem from
    Phase 2 lives here too, and the response is explicitly UTF-8.
    """
    payload = data.model_dump() if isinstance(data, BaseModel) else data
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {body}\n\n"


def sse_headers() -> dict[str, str]:
    """Headers that keep a stream flowing rather than being buffered."""
    return {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        # nginx and similar proxies buffer by default, which would defeat
        # streaming entirely.
        "X-Accel-Buffering": "no",
    }
