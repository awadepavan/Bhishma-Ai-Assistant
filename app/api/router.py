"""Assembly of the versioned API.

Only HTTP routing lives under a version prefix. The services beneath know
nothing about versions, so a future /api/v2 is a routing change rather than an
architectural one.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import chat, conversations, health, memories, profile

API_V1_PREFIX = "/api/v1"

api_router = APIRouter(prefix=API_V1_PREFIX)
api_router.include_router(health.router)
api_router.include_router(chat.router)
api_router.include_router(conversations.router)
api_router.include_router(memories.router)
api_router.include_router(profile.router)
