"""Translate provider/SDK exceptions into Bhishma's domain errors.

This is the only place that knows about `openai` exception classes, so swapping
providers does not scatter vendor-specific `except` clauses through the app.
"""

from __future__ import annotations

import logging
import re

import openai

from app.exceptions import (
    AuthenticationError,
    BhishmaError,
    InvalidInputError,
    ModelUnavailableError,
    NetworkError,
    ProviderTimeoutError,
    QuotaExceededError,
    RateLimitError,
)

logger = logging.getLogger(__name__)

# Substrings that distinguish "you are out of quota" from "you are going too fast".
_QUOTA_HINTS = ("quota", "billing", "insufficient_quota", "exceeded your current")

# Gemini answers an invalid/expired key with HTTP 400 API_KEY_INVALID rather
# than the 401 the OpenAI client maps to AuthenticationError.
_BAD_KEY_HINTS = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "api key expired",
    "valid api key",          # Gemini: "Please pass a valid API key"
    "api key not found",
)


def _describe_quota(message: str) -> str:
    """Turn a provider quota blob into one actionable sentence.

    Gemini's 429 body names the exhausted limit, the model, and how long to
    wait. Surfacing those beats a generic "try again later".
    """
    limit = re.search(r"limit:\s*(\d+)", message)
    model = re.search(r"model:\s*([\w.-]+)", message)
    retry = re.search(r"retry in ([\d.]+)s", message, re.IGNORECASE)
    per_day = "PerDay" in message

    parts = ["You have hit your Gemini free-tier quota"]
    if limit and model:
        window = "per day" if per_day else "for this window"
        parts.append(f" ({limit.group(1)} requests {window} for {model.group(1)})")
    parts.append(".")

    if per_day:
        parts.append(
            " Daily quotas do not reset for hours, so retrying will not help. "
            "Switch GEMINI_MODEL in .env to a 'lite' model, or enable billing."
        )
    elif retry:
        parts.append(f" Retry in about {float(retry.group(1)):.0f}s.")
    else:
        parts.append(" Wait a moment and try again.")
    return "".join(parts)


def translate_provider_error(exc: Exception) -> BhishmaError:
    """Map an exception raised while talking to the model into a friendly error."""
    if isinstance(exc, BhishmaError):
        return exc

    if isinstance(exc, openai.AuthenticationError):
        return AuthenticationError(detail=str(exc))

    if isinstance(exc, openai.PermissionDeniedError):
        return AuthenticationError(
            "Your API key does not have permission to use this model.",
            detail=str(exc),
        )

    if isinstance(exc, openai.RateLimitError):
        message = str(exc).lower()
        if any(hint in message for hint in _QUOTA_HINTS):
            return QuotaExceededError(_describe_quota(str(exc)), detail=str(exc))
        return RateLimitError(detail=str(exc))

    if isinstance(exc, openai.NotFoundError):
        return ModelUnavailableError(detail=str(exc))

    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError(detail=str(exc))

    if isinstance(exc, openai.APIConnectionError):
        return NetworkError(detail=str(exc))

    if isinstance(exc, openai.BadRequestError):
        message = str(exc).lower()
        if any(hint in message for hint in _BAD_KEY_HINTS):
            return AuthenticationError(detail=str(exc))
        return InvalidInputError(
            "The model rejected that request. It may be too long, or the "
            "configured model may not support a feature Bhishma used.",
            detail=str(exc),
        )

    if isinstance(exc, openai.APIStatusError):
        return BhishmaError(
            "The model provider returned an error. Please try again shortly.",
            detail=f"HTTP {exc.status_code}: {exc}",
        )

    logger.exception("Unhandled provider error")
    return BhishmaError(detail=str(exc))
