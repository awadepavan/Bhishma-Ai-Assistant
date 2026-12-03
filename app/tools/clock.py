"""The current date and time, anywhere.

Local and free: no network. The system prompt already carries the server's
local time, so this tool exists for the question it cannot answer — the time
in another place. IANA names need a time zone database; on Windows that is
the `tzdata` package, which is why it is a dependency.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel

from app.tools.base import ToolError

MAX_ZONE_CHARS = 64
_SAFE_ZONE = re.compile(r"^[A-Za-z0-9_+\-/: ]+$")
_OFFSET = re.compile(r"^(?:UTC|GMT)?\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?$", re.IGNORECASE)


class TimeResult(BaseModel):
    timezone: str
    iso: str
    date: str
    time: str
    weekday: str
    utc_offset: str


def _format_offset(offset: timedelta | None) -> str:
    seconds = int((offset or timedelta()).total_seconds())
    sign = "+" if seconds >= 0 else "-"
    seconds = abs(seconds)
    return f"{sign}{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}"


def _resolve(zone: str | None) -> tuple[timezone | ZoneInfo | None, str]:
    text = (zone or "").strip()
    if not text or text.lower() in {"local", "server"}:
        return None, "local"
    if len(text) > MAX_ZONE_CHARS or not _SAFE_ZONE.match(text):
        raise ToolError("That is not a valid time zone name.")
    if text.upper() in {"UTC", "GMT", "Z"}:
        return timezone.utc, "UTC"

    offset = _OFFSET.match(text)
    if offset:
        sign, hours, minutes = offset.groups()
        delta = timedelta(hours=int(hours), minutes=int(minutes or 0))
        if delta > timedelta(hours=14):
            raise ToolError("UTC offsets range from -12:00 to +14:00.")
        delta = delta if sign == "+" else -delta
        return timezone(delta), f"UTC{_format_offset(delta)}"

    try:
        return ZoneInfo(text), text
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ToolError(
            f"Unknown time zone {text!r}. Use an IANA name such as Asia/Tokyo, "
            "or a UTC offset such as +09:00."
        ) from exc


def current_time(zone: str | None = None, *, now: datetime | None = None) -> TimeResult:
    tz, label = _resolve(zone)
    instant = now or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    local = instant.astimezone(tz) if tz is not None else instant.astimezone()
    if tz is None:
        label = local.tzname() or "local"
    return TimeResult(
        timezone=label,
        iso=local.isoformat(timespec="seconds"),
        date=local.strftime("%Y-%m-%d"),
        time=local.strftime("%H:%M"),
        weekday=local.strftime("%A"),
        utc_offset=_format_offset(local.utcoffset()),
    )
