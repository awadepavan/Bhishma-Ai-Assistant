"""Domain errors.

Every error surfaced to a user goes through one of these so we show a friendly
message instead of a stack trace. `status_code` is used by the FastAPI handler
added in Phase 6; the CLI just prints `user_message`.
"""

from __future__ import annotations


class BhishmaError(Exception):
    """Base class for every error Bhishma raises deliberately."""

    user_message = "Something went wrong. Please try again."
    status_code = 500

    def __init__(self, user_message: str | None = None, *, detail: str | None = None):
        if user_message:
            self.user_message = user_message
        self.detail = detail
        super().__init__(self.user_message)


class ConfigurationError(BhishmaError):
    user_message = "Bhishma is not configured correctly. Check your .env file."
    status_code = 500


class AuthenticationError(BhishmaError):
    user_message = (
        "Your API key was rejected. Check GEMINI_API_KEY in .env "
        "(get one at https://aistudio.google.com/apikey)."
    )
    status_code = 401


class RateLimitError(BhishmaError):
    user_message = (
        "The model provider is rate-limiting requests. "
        "Wait a moment and try again, or switch to a model with more headroom."
    )
    status_code = 429


class QuotaExceededError(BhishmaError):
    user_message = (
        "Your provider quota is exhausted. Check your usage limits, "
        "then try again later."
    )
    status_code = 429


class ModelUnavailableError(BhishmaError):
    user_message = (
        "The configured model is not available to your API key. "
        "Run `python scripts/verify_provider.py` to see which models you can use."
    )
    status_code = 400


class ProviderTimeoutError(BhishmaError):
    user_message = "The model took too long to respond. Please try again."
    status_code = 504


class NetworkError(BhishmaError):
    user_message = "Could not reach the model provider. Check your internet connection."
    status_code = 503


class InvalidInputError(BhishmaError):
    user_message = "That input could not be processed."
    status_code = 400


class EmptyMessageError(InvalidInputError):
    user_message = "Please type a message first."


class NotFoundError(BhishmaError):
    user_message = "That item does not exist."
    status_code = 404


class DatabaseError(BhishmaError):
    user_message = (
        "Bhishma could not reach its local database. "
        "Check that the data/ folder exists and is writable."
    )
    status_code = 503


class ConversationNotFoundError(NotFoundError):
    user_message = "That conversation no longer exists."


class InvalidConversationIdError(InvalidInputError):
    user_message = "That is not a valid conversation id."


class CorruptedHistoryError(BhishmaError):
    user_message = (
        "Part of this conversation's stored history could not be read and was skipped."
    )
    status_code = 500


class AgentLoopError(BhishmaError):
    user_message = (
        "That request took too many steps to answer. Try asking it more simply."
    )
    status_code = 500
