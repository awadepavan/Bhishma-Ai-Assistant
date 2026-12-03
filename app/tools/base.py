"""The shape every non-memory tool call takes."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.capabilities.models import ToolGroup
from app.diagnostics.turn import ToolInvocation

logger = logging.getLogger(__name__)


class ToolStatus(str, Enum):
    ok = "ok"
    error = "error"
    timeout = "timeout"
    unavailable = "unavailable"
    budget_exhausted = "budget_exhausted"


class ToolResult(BaseModel):
    """What the model receives from a tool: data, or an honest failure.

    `status` is always present, so the model can never mistake a failure for
    an empty success. On anything other than `ok`, `data` is absent — there is
    no partial or guessed payload for it to repeat.
    """

    model_config = ConfigDict(extra="forbid")

    tool: str
    status: ToolStatus
    data: dict[str, Any] | None = None
    error: str | None = None
    source: str | None = None
    retrieved_at: str | None = None

    def render(self) -> str:
        return self.model_dump_json(exclude_none=True)


class ToolError(Exception):
    """An expected failure whose message is safe to show the model."""

    status = ToolStatus.error


class ToolTimeoutError(ToolError):
    status = ToolStatus.timeout


class ToolUnavailableError(ToolError):
    status = ToolStatus.unavailable


BUDGET_EXHAUSTED_MESSAGE = (
    "The tool budget for this turn is used up. Answer with what you already have, "
    "and say plainly if something could not be looked up."
)
UNEXPECTED_FAILURE_MESSAGE = "The tool failed unexpectedly."


def _count(data: dict[str, Any]) -> int:
    results = data.get("results")
    return len(results) if isinstance(results, list) else 1


async def run_external_tool(
    context: Any,
    *,
    name: str,
    group: ToolGroup,
    summary: str,
    operation: Callable[[], Awaitable[BaseModel]],
    timeout: float,
    source: str | None = None,
) -> str:
    """Run one tool call with its budget, timeout and diagnostics.

    Never raises for a tool failure. The result is always a rendered
    `ToolResult`, so the agent loop continues and the model reports the
    failure instead of the turn crashing. Cancellation still propagates.
    """
    invocation = ToolInvocation(name=name, arguments_summary=summary, group=group.value)
    started = time.perf_counter()
    diagnostics = getattr(context, "diagnostics", None)

    try:
        if not context.consume_external_budget():
            result = ToolResult(
                tool=name, status=ToolStatus.budget_exhausted, error=BUDGET_EXHAUSTED_MESSAGE
            )
        else:
            if diagnostics is not None:
                diagnostics.external_tool_calls += 1
            try:
                payload = await asyncio.wait_for(operation(), timeout=timeout)
            except asyncio.TimeoutError:
                result = ToolResult(
                    tool=name,
                    status=ToolStatus.timeout,
                    error=f"The {group.value.replace('_', ' ')} service did not respond in time.",
                )
            except ToolError as exc:
                result = ToolResult(tool=name, status=exc.status, error=str(exc))
            except Exception as exc:  # noqa: BLE001 - a tool must never break the turn
                # The type only. A provider exception can carry a URL with a key
                # in it, and that must not reach a log line.
                logger.warning("Tool %s failed unexpectedly: %s", name, type(exc).__name__)
                result = ToolResult(
                    tool=name, status=ToolStatus.error, error=UNEXPECTED_FAILURE_MESSAGE
                )
            else:
                data = payload.model_dump(mode="json")
                invocation.result_count = _count(data)
                result = ToolResult(
                    tool=name,
                    status=ToolStatus.ok,
                    data=data,
                    source=source,
                    retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
    finally:
        invocation.duration_ms = round((time.perf_counter() - started) * 1000, 2)

    invocation.status = result.status.value
    invocation.success = result.status is ToolStatus.ok
    if not invocation.success:
        invocation.error = result.status.value
    if diagnostics is not None:
        diagnostics.record(invocation)
    return result.render()
