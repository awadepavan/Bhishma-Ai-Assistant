"""FastAPI application factory.

Importing this module has no side effects: no tables are created, no
connection is opened and no provider is contacted. Everything happens inside
the lifespan handler, so `from app.main import app` is safe in tests and in
tooling that merely inspects the app.

Run it with:

    .venv/Scripts/python.exe -m uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import register_exception_handlers
from app.api.middleware import RequestContextMiddleware
from app.api.router import api_router
from app.config import Settings, get_settings
from app.database.database import dispose_engine, init_database

logger = logging.getLogger(__name__)

DESCRIPTION = """\
HTTP API for **Bhishma**, a private personal AI assistant with persistent
long-term memory.

Three storage concepts are kept deliberately separate:

* **Conversations** — raw message history. "What did we talk about?"
* **Memories** — distilled durable facts. "What does Bhishma know about me?"
* **Profile** — structured identity. "Who am I?"

Memory crosses conversations; raw messages never do.

**Cost:** one chat message is exactly one model request. Every conversation,
memory and profile endpoint is pure database work and consumes no provider
quota at all.
"""

TAGS_METADATA = [
    {"name": "Chat", "description": "Send messages and stream replies."},
    {"name": "Conversations", "description": "Create, browse, rename and delete chats."},
    {"name": "Memories", "description": "Inspect and manage what Bhishma remembers."},
    {"name": "Profile", "description": "Structured identity: name, occupation, location."},
    {"name": "Health", "description": "Liveness and readiness. Never calls the provider."},
]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the database lifecycle explicitly, at startup rather than at import."""
    settings: Settings = app.state.settings
    logger.info("Starting Bhishma API (provider=%s)", settings.llm_provider)
    await init_database()
    try:
        yield
    finally:
        await dispose_engine()
        logger.info("Bhishma API stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Tests call this directly with their own settings."""
    settings = settings or get_settings()

    app = FastAPI(
        title="Bhishma API",
        description=DESCRIPTION,
        version="1.0.0",
        openapi_tags=TAGS_METADATA,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.state.settings = settings

    if settings.cors_origins:
        # Explicit origins only. A wildcard with credentials is never a default.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-Request-ID", "X-Bhishma-User"],
            expose_headers=["X-Request-ID"],
        )

    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
