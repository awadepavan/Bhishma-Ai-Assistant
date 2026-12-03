"""FastAPI dependencies: identity and services.

Routes never construct services or touch SQLAlchemy. They ask for what they
need, which keeps handlers thin and lets tests override any piece.
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header

from app.config import Settings, get_settings
from app.conversation.maintenance import ConversationMaintenanceService
from app.conversation.summariser import build_summariser
from app.database.database import get_session_factory
from app.database.models import DEFAULT_USER_ID
from app.memory.embeddings.provider import build_embedding_provider
from app.memory.embeddings.service import EmbeddingService
from app.memory.service import MemoryService, ProfileService
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService

logger = logging.getLogger(__name__)


def get_app_settings() -> Settings:
    return get_settings()


AppSettings = Annotated[Settings, Depends(get_app_settings)]


async def get_current_user(
    settings: AppSettings,
    x_bhishma_user: Annotated[str | None, Header()] = None,
) -> uuid.UUID:
    """Resolve the acting user.

    Development-only: there is no authentication yet. A header may name a user
    (useful for testing isolation), otherwise the single local user is used.

    The important part is the *shape*: every route receives its user through
    this dependency and no route body accepts a `user_id`. Adding real
    authentication later means replacing this function, nothing else.
    """
    if x_bhishma_user and settings.debug_mode:
        try:
            return uuid.UUID(x_bhishma_user.strip())
        except (ValueError, AttributeError):
            # A malformed header falls back to the default user rather than
            # failing the request; it carries no authority either way.
            pass
    return DEFAULT_USER_ID


CurrentUser = Annotated[uuid.UUID, Depends(get_current_user)]


def get_conversation_service(user_id: CurrentUser) -> ConversationService:
    return ConversationService(get_session_factory(), user_id=user_id)


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService | None:
    """One embedding service for the process.

    Cached so the query-vector cache and the quota cooldown are shared across
    requests — a cooldown that reset on every request would not be a cooldown.
    Returns None if embeddings cannot be configured at all, which leaves every
    caller on the lexical path rather than failing.
    """
    settings = get_settings()
    try:
        provider = build_embedding_provider(settings)
    except Exception:  # noqa: BLE001 - misconfiguration must not break the API
        logger.warning("Semantic memory unavailable; using lexical retrieval only")
        return None

    return EmbeddingService(
        provider,
        batch_size=settings.embedding_batch_size,
        cooldown_seconds=settings.embedding_cooldown_seconds,
    )


def get_memory_service(user_id: CurrentUser, settings: AppSettings) -> MemoryService:
    return MemoryService(
        get_session_factory(),
        user_id=user_id,
        embeddings=get_embedding_service(),
        retrieval_mode=settings.memory_retrieval_mode,
    )


@lru_cache(maxsize=1)
def _summariser():
    """One summariser for the process.

    Cached for the same reason the embedding service is: it holds a client and
    remembers whether the provider accepted structured output, and rediscovering
    that on every request would waste a request each time.
    """
    return build_summariser()


def get_maintenance_service(settings: AppSettings) -> ConversationMaintenanceService:
    """Read-only for the API. Routes inspect summaries; they never create them.

    Summarisation happens inside a chat turn, where the latency belongs to a
    turn the user is already waiting on. Letting a GET trigger a model request
    would make an inspection endpoint quietly cost quota.
    """
    return ConversationMaintenanceService(
        get_session_factory(), summariser=None, settings=settings
    )


def get_profile_service(user_id: CurrentUser) -> ProfileService:
    return ProfileService(get_session_factory(), user_id=user_id)


def get_chat_service(user_id: CurrentUser, settings: AppSettings) -> ChatService:
    """The same ChatService the CLI uses; only the caller differs."""
    return ChatService(
        session_factory=get_session_factory(),
        settings=settings,
        user_id=user_id,
        embeddings=get_embedding_service(),
        summariser=_summariser(),
    )


Conversations = Annotated[ConversationService, Depends(get_conversation_service)]
Maintenance = Annotated[
    ConversationMaintenanceService, Depends(get_maintenance_service)
]
Memories = Annotated[MemoryService, Depends(get_memory_service)]
Profile = Annotated[ProfileService, Depends(get_profile_service)]
Chat = Annotated[ChatService, Depends(get_chat_service)]
