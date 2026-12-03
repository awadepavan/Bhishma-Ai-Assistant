"""Chat request and response models."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

MAX_MESSAGE_LENGTH = 32_000


class ChatRequest(BaseModel):
    """Only a message and an optional conversation.

    Deliberately no model, temperature, system prompt or tool configuration:
    agent behaviour is server-side policy, not a client input.
    """

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    conversation_id: uuid.UUID | None = None

    @field_validator("message")
    @classmethod
    def _strip(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("message must not be blank")
        return text


class MemoryActionResponse(BaseModel):
    """Coarse, safe description of a memory side effect."""

    action: str = Field(examples=["remember"])
    success: bool


class TurnDiagnosticsResponse(BaseModel):
    """Counts only. Never contents, prompts or reasoning."""

    memories_injected: int
    memory_tool_calls: int
    tool_cache_hits: int
    history_items_total: int
    history_items_used: int

    # Semantic retrieval. Counts and a mode name; no vectors, no scores.
    retrieval_mode: str | None = None
    semantic_candidates: int = 0
    lexical_candidates: int = 0
    merged_candidates: int = 0
    retrieval_fell_back: bool = False
    query_embedding_calls: int = 0
    embedding_cache_hits: int = 0

    # Capability routing, as flags and counts. Booleans rather than names so
    # the payload stays within "counts, booleans and a mode name".
    # False when the request was not about the user and was declined before
    # any retrieval, tool call or model request.
    in_scope: bool = True
    used_direct_llm: bool = False
    used_memory: bool = False
    used_rag: bool = False
    used_tools: bool = False
    knowledge_chunks_injected: int = 0
    external_tool_calls: int = 0
    unavailable_tool_count: int = 0


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: uuid.UUID | None = None
    response: str
    created_at: datetime
    title: str | None = Field(
        default=None, description="Set when this turn named a new conversation."
    )
    memory_action: MemoryActionResponse | None = None
    diagnostics: TurnDiagnosticsResponse | None = Field(
        default=None,
        description="Only present when the server runs in debug mode and ?debug=true.",
    )
