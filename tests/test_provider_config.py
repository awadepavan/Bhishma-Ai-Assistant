"""Phase 2 tests: provider configuration and error translation.

None of these hit the network.
"""

from __future__ import annotations

import openai
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.exceptions import (
    AuthenticationError,
    ConfigurationError,
    ModelUnavailableError,
    NetworkError,
    QuotaExceededError,
    RateLimitError,
)
from app.providers.errors import translate_provider_error
from app.providers.registry import build_client, resolve_provider_config
from tests.conftest import make_settings


class TestProviderResolution:
    def test_gemini_uses_openai_compatible_endpoint(self, settings):
        config = resolve_provider_config(settings)
        assert config.name == "gemini"
        assert config.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
        assert config.chat_model == "gemini-test"
        assert config.api_key == "test-key-1234"

    def test_switching_provider_needs_no_code_change(self):
        settings = make_settings(
            llm_provider="openai", openai_api_key="sk-test", openai_model="gpt-4o-mini"
        )
        config = resolve_provider_config(settings)
        assert config.name == "openai"
        assert config.chat_model == "gpt-4o-mini"

    def test_custom_provider_requires_url_and_model(self):
        with pytest.raises(ValidationError, match="CUSTOM_BASE_URL"):
            make_settings(llm_provider="custom", custom_api_key="k")

    def test_complete_custom_provider_resolves(self):
        settings = make_settings(
            llm_provider="custom",
            custom_api_key="k",
            custom_base_url="https://llm.internal/v1/",
            custom_model="local-model",
        )
        config = resolve_provider_config(settings)
        assert (config.name, config.chat_model) == ("custom", "local-model")

    def test_resolver_guards_against_a_hand_built_incomplete_config(self):
        """Defence in depth: the resolver does not trust that validation ran."""
        settings = Settings.model_construct(llm_provider="custom", custom_api_key=None)
        with pytest.raises(ConfigurationError):
            resolve_provider_config(settings)

    def test_missing_api_key_fails_at_startup_not_at_call_time(self):
        with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
            make_settings(gemini_api_key=None)

    def test_api_key_is_not_exposed_by_repr(self, settings):
        assert "test-key-1234" not in repr(settings)


class TestClientConstruction:
    def test_client_carries_timeout_and_retries(self, settings):
        client = build_client(resolve_provider_config(settings), settings)
        assert str(client.base_url).startswith("https://generativelanguage.googleapis.com")
        assert client.timeout == settings.request_timeout_seconds
        assert client.max_retries == settings.max_retries


def _response(status: int) -> openai.APIStatusError:
    import httpx

    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    return httpx.Response(status_code=status, request=request, json={"error": {}})


class TestErrorTranslation:
    """Every provider failure must become a friendly message, never a traceback."""

    def test_bad_key(self):
        exc = openai.AuthenticationError("invalid key", response=_response(401), body=None)
        assert isinstance(translate_provider_error(exc), AuthenticationError)

    def test_rate_limit_vs_quota_are_distinguished(self):
        rate = openai.RateLimitError("too many requests", response=_response(429), body=None)
        quota = openai.RateLimitError(
            "You exceeded your current quota", response=_response(429), body=None
        )
        assert isinstance(translate_provider_error(rate), RateLimitError)
        assert isinstance(translate_provider_error(quota), QuotaExceededError)

    def test_unknown_model(self):
        exc = openai.NotFoundError("model not found", response=_response(404), body=None)
        assert isinstance(translate_provider_error(exc), ModelUnavailableError)

    def test_network_failure(self):
        import httpx

        exc = openai.APIConnectionError(
            request=httpx.Request("POST", "https://example.test")
        )
        assert isinstance(translate_provider_error(exc), NetworkError)

    def test_unexpected_error_still_yields_a_user_message(self):
        err = translate_provider_error(RuntimeError("boom"))
        assert err.user_message
        assert "boom" not in err.user_message
        assert err.detail == "boom"

    def test_gemini_reports_a_bad_key_as_an_auth_problem_despite_http_400(self):
        """Gemini returns 400 API_KEY_INVALID where OpenAI would return 401."""
        exc = openai.BadRequestError(
            "Error code: 400 - [{'error': {'code': 400, "
            "'message': 'Please pass a valid API key', 'status': 'INVALID_ARGUMENT'}}]",
            response=_response(400),
            body=None,
        )
        assert isinstance(translate_provider_error(exc), AuthenticationError)


class TestQuotaMessages:
    """The exact 429 body Gemini returned when the free daily quota ran out."""

    REAL_BODY = (
        "Error code: 429 - [{'error': {'code': 429, 'message': 'You exceeded your "
        "current quota, please check your plan and billing details. "
        "Quota exceeded for metric: generativelanguage.googleapis.com/"
        "generate_content_free_tier_requests, limit: 20, model: gemini-3.7-flash "
        "Please retry in 57.778121194s.', 'status': 'RESOURCE_EXHAUSTED', "
        "'details': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}}]"
    )

    def test_daily_quota_names_the_limit_and_model(self):
        err = translate_provider_error(
            openai.RateLimitError(self.REAL_BODY, response=_response(429), body=None)
        )
        assert isinstance(err, QuotaExceededError)
        assert "20 requests per day" in err.user_message
        assert "gemini-3.7-flash" in err.user_message

    def test_daily_quota_does_not_tell_the_user_to_retry(self):
        """Retrying a per-day quota is useless; the message must not suggest it."""
        err = translate_provider_error(
            openai.RateLimitError(self.REAL_BODY, response=_response(429), body=None)
        )
        assert "will not help" in err.user_message
        assert "Retry in about" not in err.user_message

    def test_short_window_limit_does_suggest_waiting(self):
        body = (
            "You exceeded your current quota. limit: 10, model: gemini-3.5-flash-lite "
            "Please retry in 31.5s."
        )
        err = translate_provider_error(
            openai.RateLimitError(body, response=_response(429), body=None)
        )
        assert "Retry in about 32s" in err.user_message
