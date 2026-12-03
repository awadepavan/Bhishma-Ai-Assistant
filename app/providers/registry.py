"""Provider isolation.

Everything that knows a specific LLM vendor exists lives in this module. The
rest of Bhishma only ever sees an Agents-SDK `Model` object, so switching from
Gemini to OpenAI (or any OpenAI-compatible endpoint) is an .env change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from agents import OpenAIChatCompletionsModel, set_default_openai_api, set_tracing_disabled
from openai import AsyncOpenAI

from app.config import Settings, get_settings
from app.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

_runtime_configured = False


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Resolved, vendor-neutral description of the active provider."""

    name: str
    api_key: str
    base_url: str | None
    chat_model: str
    embedding_model: str | None


def resolve_provider_config(settings: Settings | None = None) -> ProviderConfig:
    """Pick the credentials/model for whichever provider LLM_PROVIDER names."""
    settings = settings or get_settings()
    # An explicit EMBEDDING_MODEL overrides the provider's default, so the
    # embedding model can be changed without touching the chat model.
    override = settings.embedding_model

    if settings.llm_provider == "gemini":
        if settings.gemini_api_key is None:
            raise ConfigurationError("GEMINI_API_KEY is not set.")
        return ProviderConfig(
            name="gemini",
            api_key=settings.gemini_api_key.get_secret_value(),
            base_url=settings.gemini_base_url,
            chat_model=settings.gemini_model,
            embedding_model=override or settings.gemini_embedding_model,
        )

    if settings.llm_provider == "openai":
        if settings.openai_api_key is None:
            raise ConfigurationError("OPENAI_API_KEY is not set.")
        return ProviderConfig(
            name="openai",
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            chat_model=settings.openai_model,
            embedding_model=override or "text-embedding-3-small",
        )

    if settings.llm_provider == "custom":
        if not (settings.custom_api_key and settings.custom_base_url and settings.custom_model):
            raise ConfigurationError(
                "CUSTOM_API_KEY, CUSTOM_BASE_URL and CUSTOM_MODEL must all be set."
            )
        return ProviderConfig(
            name="custom",
            api_key=settings.custom_api_key.get_secret_value(),
            base_url=settings.custom_base_url,
            chat_model=settings.custom_model,
            embedding_model=override,
        )

    raise ConfigurationError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")


def build_client(config: ProviderConfig, settings: Settings | None = None) -> AsyncOpenAI:
    """An OpenAI-compatible async client pointed at the active provider."""
    settings = settings or get_settings()
    return AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    )


def configure_runtime(settings: Settings | None = None) -> None:
    """Global Agents-SDK setup. Safe to call more than once.

    Two things matter for non-OpenAI providers:

    * Gemini exposes Chat Completions, not the Responses API, so the SDK's
      default API must be switched or every call 404s.
    * Tracing uploads spans to OpenAI's servers and needs an OpenAI key, which
      we do not have when running on Gemini.
    """
    global _runtime_configured
    if _runtime_configured:
        return

    settings = settings or get_settings()
    set_default_openai_api("chat_completions")
    set_tracing_disabled(not settings.enable_tracing)
    _runtime_configured = True
    logger.debug(
        "Agents runtime configured (api=chat_completions, tracing=%s)",
        settings.enable_tracing,
    )


def build_model(settings: Settings | None = None) -> OpenAIChatCompletionsModel:
    """The `Model` object handed to every Agent in the application."""
    settings = settings or get_settings()
    configure_runtime(settings)
    config = resolve_provider_config(settings)
    logger.info("Using provider=%s model=%s", config.name, config.chat_model)
    return OpenAIChatCompletionsModel(
        model=config.chat_model,
        openai_client=build_client(config, settings),
    )
