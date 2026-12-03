"""Health and readiness. Neither endpoint ever calls the model provider."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.dependencies import AppSettings
from app.database.database import healthcheck

router = APIRouter(prefix="/health", tags=["Health"])

API_VERSION = "1.0.0"


class HealthResponse(BaseModel):
    status: str
    version: str


class ProviderStatus(BaseModel):
    """Configuration-level only. Never a key, a prefix, or usage data."""

    provider: str
    configured: bool


class ReadinessResponse(BaseModel):
    status: str
    database: bool
    provider: ProviderStatus


@router.get("", response_model=HealthResponse, summary="Liveness check")
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=API_VERSION)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness check",
    description=(
        "Verifies the database answers and that a provider is configured. "
        "Deliberately does **not** call the provider: readiness must not "
        "consume quota."
    ),
)
async def ready(settings: AppSettings) -> ReadinessResponse:
    database_ok = await healthcheck()
    configured = bool(
        {
            "gemini": settings.gemini_api_key,
            "openai": settings.openai_api_key,
            "custom": settings.custom_api_key,
        }.get(settings.llm_provider)
    )
    return ReadinessResponse(
        status="ok" if database_ok and configured else "degraded",
        database=database_ok,
        provider=ProviderStatus(provider=settings.llm_provider, configured=configured),
    )
