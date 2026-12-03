"""Translation between Agents SDK items and stored messages.

This module is the only place that knows the *shape* of a
`TResponseInputItem`. Two facts drive the design:

* Not every item is a chat message. Tool activity arrives as
  ``{"type": "function_call", "call_id": ..., "name": ..., "arguments": ...}``
  with **no `role` key at all**, so `role` must be nullable.
* The stored `raw_item` is canonical and round-trips losslessly. `role`,
  `content` and `item_type` are convenience projections for the UI and for
  future history search; they are never fed back to the SDK.
"""

from __future__ import annotations

import logging
from typing import Any

from app.database.models import ITEM_TYPES, MESSAGE_ROLES
from app.database.repositories.messages import NewMessage

logger = logging.getLogger(__name__)

# Content part types that carry displayable text.
_TEXT_PART_KEYS = ("text", "transcript", "refusal")


def _as_dict(item: Any) -> dict[str, Any]:
    """SDK items are TypedDicts (plain dicts), but tolerate pydantic models."""
    if isinstance(item, dict):
        return item
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        return dump(exclude_none=True)
    raise TypeError(f"Unsupported session item type: {type(item)!r}")


def extract_text(item: dict[str, Any]) -> str | None:
    """Best-effort readable text for an item, or None if it has none."""
    content = item.get("content")

    if isinstance(content, str):
        return content or None

    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                for key in _TEXT_PART_KEYS:
                    value = part.get(key)
                    if isinstance(value, str) and value:
                        parts.append(value)
                        break
        joined = "".join(parts).strip()
        return joined or None

    # Tool results carry their payload in `output` rather than `content`.
    output = item.get("output")
    if isinstance(output, str):
        return output or None

    return None


def classify(item: dict[str, Any]) -> str:
    """Map an item to one of the coarse ITEM_TYPES values."""
    item_type = item.get("type")
    if isinstance(item_type, str) and item_type in ITEM_TYPES:
        return item_type
    if item_type is None and item.get("role") is not None:
        return "message"  # plain {"role": ..., "content": ...} inputs omit "type"
    return "other"


def project(item: Any) -> NewMessage:
    """Turn one SDK item into a storable row."""
    data = _as_dict(item)
    role = data.get("role")
    if role is not None and role not in MESSAGE_ROLES:
        logger.debug("Unrecognised role %r stored as NULL", role)
        role = None
    return NewMessage(
        raw_item=data,
        role=role,
        content=extract_text(data),
        item_type=classify(data),
    )


def project_all(items: list[Any]) -> list[NewMessage]:
    return [project(item) for item in items]
