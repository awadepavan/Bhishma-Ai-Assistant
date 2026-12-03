"""Context-window strategies — the plug point for Phase 8.

Phase 3 stores complete history and sends complete history. As conversations
grow this must change, and every future approach (recent-message windows,
summarisation, semantic retrieval over history) is a different implementation
of `HistoryWindow`. Nothing else in the codebase needs to change when one is
added: `DatabaseSession` takes a window and applies it in `get_items`.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class HistoryWindow(Protocol):
    """Chooses which stored items are sent to the model."""

    def select(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ...


class FullHistory:
    """Send everything. The Phase 3 default: correct, and simple."""

    def select(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items


class RecentTurnsWindow:
    """Keep only the most recent `max_items`, without breaking tool pairs.

    Naive slicing is unsafe: if a `function_call_output` survives but the
    `function_call` that produced it is cut, providers reject the request as
    malformed history. This re-attaches any orphaned call.
    """

    def __init__(self, max_items: int) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_items = max_items

    def select(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(items) <= self.max_items:
            return items

        kept = items[-self.max_items :]
        dropped = items[: -self.max_items]

        needed = {
            item.get("call_id")
            for item in kept
            if item.get("type") == "function_call_output" and item.get("call_id")
        }
        present = {
            item.get("call_id") for item in kept if item.get("type") == "function_call"
        }
        missing = needed - present
        if not missing:
            return kept

        rescued = [
            item
            for item in dropped
            if item.get("type") == "function_call" and item.get("call_id") in missing
        ]
        logger.debug("Re-attached %d orphaned tool call(s) to the window", len(rescued))
        return rescued + kept


# Rough characters-per-token for English plus JSON punctuation. Gemini does not
# expose a local tokenizer, and spending an API call to count tokens would
# defeat the purpose, so this is a documented approximation. It errs on the
# side of over-counting, which keeps us inside the real budget.
CHARS_PER_TOKEN = 3.5

# Fixed overhead per item for role/type wrapper fields.
PER_ITEM_TOKEN_OVERHEAD = 4


def estimate_tokens(item: dict[str, Any]) -> int:
    """Approximate token cost of one session item."""
    text_length = 0
    content = item.get("content")
    if isinstance(content, str):
        text_length += len(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                for value in part.values():
                    if isinstance(value, str):
                        text_length += len(value)
            elif isinstance(part, str):
                text_length += len(part)
    for key in ("output", "arguments", "name"):
        value = item.get(key)
        if isinstance(value, str):
            text_length += len(value)
    return int(text_length / CHARS_PER_TOKEN) + PER_ITEM_TOKEN_OVERHEAD


class TokenBudgetWindow:
    """Keep the newest items that fit a token budget.

    The database still holds every message; this only decides what is sent to
    the model. Three invariants:

    * The newest items are kept — recent context matters most.
    * The final item is always kept, even if it alone exceeds the budget.
      Dropping the message being answered would be absurd.
    * Tool pairs are never split: a `function_call_output` without its
      `function_call` is malformed history that providers reject.
    """

    def __init__(self, max_tokens: int = 6000, max_items: int | None = 60) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_tokens = max_tokens
        self.max_items = max_items

    def select(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return items

        kept: list[dict[str, Any]] = []
        used = 0
        for item in reversed(items):
            cost = estimate_tokens(item)
            if kept and used + cost > self.max_tokens:
                break
            if self.max_items is not None and len(kept) >= self.max_items:
                break
            kept.append(item)
            used += cost

        kept.reverse()
        if len(kept) == len(items):
            return items

        logger.debug(
            "History trimmed to %d/%d items (~%d tokens)", len(kept), len(items), used
        )
        return _repair_tool_pairs(items, kept)


def _repair_tool_pairs(
    all_items: list[dict[str, Any]], kept: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Re-attach any `function_call` whose output survived the cut."""
    needed = {
        item.get("call_id")
        for item in kept
        if item.get("type") == "function_call_output" and item.get("call_id")
    }
    present = {item.get("call_id") for item in kept if item.get("type") == "function_call"}
    missing = needed - present
    if not missing:
        return kept

    dropped_count = len(all_items) - len(kept)
    rescued = [
        item
        for item in all_items[:dropped_count]
        if item.get("type") == "function_call" and item.get("call_id") in missing
    ]
    if rescued:
        logger.debug("Re-attached %d orphaned tool call(s)", len(rescued))
    return rescued + kept
