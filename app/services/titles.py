"""Deterministic conversation titles.

Titles are derived locally and never cost a Gemini request. On the free tier an
extra call per conversation is a meaningful share of the daily quota, and a
title is not worth one. AI-generated titles can be added later behind a flag.
"""

from __future__ import annotations

import re

MAX_TITLE_LENGTH = 52
_WHITESPACE = re.compile(r"\s+")
# Strip common lead-ins so the title carries the actual subject.
_LEAD_INS = re.compile(
    r"^(?:hey|hi|hello|please|can you|could you|would you|i want to|i'd like to|"
    r"help me|tell me|explain to me)\b[\s,]*",
    re.IGNORECASE,
)


def derive_title(first_message: str, *, max_length: int = MAX_TITLE_LENGTH) -> str:
    """Build a short title from the first user message.

    Truncation happens on a word boundary so titles never end mid-word.
    """
    raw = (first_message or "").strip()
    if not raw:
        return "New conversation"

    # Take the first line BEFORE collapsing whitespace, or the newline that
    # separates a question from a pasted code block is already gone and the
    # code leaks into the title.
    text = _WHITESPACE.sub(" ", raw.split("\n", 1)[0]).strip()
    text = _LEAD_INS.sub("", text).strip()

    # Prefer the first sentence when it is a reasonable length.
    sentence = re.split(r"(?<=[.?!])\s", text, maxsplit=1)[0].strip()
    if 0 < len(sentence) <= max_length:
        text = sentence

    if not text:
        return "New conversation"

    if len(text) <= max_length:
        return text.rstrip(" .,:;-")

    truncated = text[:max_length]
    if " " in truncated:
        # Do not leave a mangled partial word at the end.
        truncated = truncated.rsplit(" ", 1)[0]
    return truncated.rstrip(" .,:;-") + "\u2026"
