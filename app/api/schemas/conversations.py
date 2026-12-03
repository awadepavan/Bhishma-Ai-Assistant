"""Conversation API models."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

MAX_TITLE_LENGTH = 200


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=MAX_TITLE_LENGTH)


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_TITLE_LENGTH)

    @field_validator("title")
    @classmethod
    def _strip(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("title must not be blank")
        return text


class ConversationResponse(BaseModel):
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime
    archived: bool
    message_count: int


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: str = Field(examples=["user", "assistant"])
    content: str
    created_at: datetime


class ConversationDetailResponse(ConversationResponse):
    messages: list[MessageResponse]


class ConversationDecision(BaseModel):
    """One choice the conversation made, with how settled it is."""

    subject: str
    state: str = Field(examples=["decided", "rejected", "considered", "proposed"])


class ConversationSummaryResponse(BaseModel):
    """The derived summary of one conversation.

    Read-only by design. The summary is derived state: if it is wrong the fix
    is to regenerate it from the raw messages, not to let it be edited into
    something the conversation never said.
    """

    overview: str
    current_goal: str | None
    decisions: list[ConversationDecision]
    constraints: list[str]
    important_facts: list[str]
    unresolved_items: list[str]
    covered_through_message: int
    revision: int


class ConversationContextResponse(BaseModel):
    """What Bhishma has to work with when continuing this conversation.

    Deliberately narrow. It reports the summary, the conversation-local facts
    and a few counts — never prompts, model names, token budgets, retrieval
    scores or anything else about how the context is assembled.
    """

    conversation_id: uuid.UUID
    summary: ConversationSummaryResponse | None
    facts: list[str]
    message_count: int
    summarised_message_count: int
