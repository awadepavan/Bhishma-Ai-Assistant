"""One error contract for the whole API.

Every failure — domain, validation or unexpected — leaves the API in the same
envelope:

    {"error": {"code": "...", "message": "...", "details": null}}

Clients can branch on `code`; `message` is safe to show a user. Nothing else
escapes: no SQL, no stack traces, no provider payloads, no file paths.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.exceptions import (
    AgentLoopError,
    AuthenticationError,
    BhishmaError,
    ConversationNotFoundError,
    CorruptedHistoryError,
    DatabaseError,
    EmptyMessageError,
    InvalidConversationIdError,
    InvalidInputError,
    ModelUnavailableError,
    NetworkError,
    NotFoundError,
    ProviderTimeoutError,
    QuotaExceededError,
    RateLimitError,
)

logger = logging.getLogger(__name__)


class ErrorDetail(BaseModel):
    code: str = Field(examples=["conversation_not_found"])
    message: str = Field(examples=["Conversation not found."])
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# Stable public codes. The exception class is internal; this string is API.
ERROR_CODES: dict[type[BhishmaError], str] = {
    EmptyMessageError: "empty_message",
    InvalidConversationIdError: "invalid_conversation_id",
    InvalidInputError: "validation_error",
    ConversationNotFoundError: "conversation_not_found",
    NotFoundError: "not_found",
    AuthenticationError: "provider_invalid_key",
    QuotaExceededError: "provider_quota_exceeded",
    RateLimitError: "provider_rate_limited",
    ModelUnavailableError: "provider_model_unavailable",
    ProviderTimeoutError: "provider_timeout",
    NetworkError: "provider_unavailable",
    DatabaseError: "database_unavailable",
    AgentLoopError: "agent_loop",
    CorruptedHistoryError: "corrupted_history",
}


def code_for(error: BhishmaError) -> str:
    """Most specific registered code for this exception type."""
    for klass in type(error).__mro__:
        if klass in ERROR_CODES:
            return ERROR_CODES[klass]
    return "internal_error"


def error_response(
    *, code: str, message: str, status_code: int, details: Any | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            error=ErrorDetail(code=code, message=message, details=details)
        ).model_dump(),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers so no raw exception ever reaches a client."""

    @app.exception_handler(BhishmaError)
    async def _domain_error(request: Request, exc: BhishmaError) -> JSONResponse:
        # `detail` holds the technical cause: logged, never returned.
        logger.warning(
            "request_id=%s domain_error=%s detail=%s",
            getattr(request.state, "request_id", "-"),
            type(exc).__name__,
            exc.detail,
        )
        return error_response(
            code=code_for(exc), message=exc.user_message, status_code=exc.status_code
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Same envelope as everything else, rather than FastAPI's default shape.
        details = [
            {
                "field": ".".join(str(part) for part in error.get("loc", ())[1:]),
                "message": error.get("msg", ""),
            }
            for error in exc.errors()
        ]
        return error_response(
            code="validation_error",
            message="The request was not valid.",
            status_code=422,  # HTTP_422_UNPROCESSABLE_CONTENT
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {
            404: "not_found",
            405: "method_not_allowed",
            401: "unauthorized",
            403: "forbidden",
        }
        return error_response(
            code=codes.get(exc.status_code, "http_error"),
            message=str(exc.detail),
            status_code=exc.status_code,
        )

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Full traceback to the log; a generic message to the client.
        logger.exception(
            "request_id=%s unhandled error on %s",
            getattr(request.state, "request_id", "-"),
            request.url.path,
        )
        return error_response(
            code="internal_error",
            message="Something went wrong. Please try again.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
