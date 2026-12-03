"""Deterministic detection of explicit memory commands.

"Remember that I prefer Python" is unambiguous. Making a small model decide
whether to call a tool for it is both unreliable and wasteful, so these are
recognised and executed in plain Python before the run starts.

This is deliberately **not** a natural-language parser. It matches a short list
of high-confidence phrasings and returns None for everything else, which falls
through to the agent. A missed command costs nothing; a wrongly parsed one
would corrupt memory, so the patterns stay narrow.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum

from app.memory.schemas import MAX_CONTENT_LENGTH, MemoryCategory

logger = logging.getLogger(__name__)


class CommandKind(str, Enum):
    remember = "remember"
    forget = "forget"
    update = "update"


# Each pattern captures the payload in group "body".
_REMEMBER_PATTERNS = [
    re.compile(r"^(?:please\s+)?remember\s+(?:that\s+|this[:,]?\s+)?(?P<body>.+)$", re.I),
    re.compile(r"^(?:please\s+)?(?:don'?t|do not)\s+forget\s+(?:that\s+)?(?P<body>.+)$", re.I),
    re.compile(r"^(?:please\s+)?keep\s+in\s+mind\s+(?:that\s+)?(?P<body>.+)$", re.I),
    re.compile(r"^(?:please\s+)?make\s+a\s+note\s+(?:that\s+)?(?P<body>.+)$", re.I),
]

_FORGET_PATTERNS = [
    re.compile(r"^(?:please\s+)?forget\s+(?:that\s+|about\s+)?(?P<body>.+)$", re.I),
    re.compile(
        r"^(?:please\s+)?(?:remove|delete|drop)\s+(?:the\s+)?(?:memory|note)\s+"
        r"(?:about\s+|that\s+|regarding\s+)?(?P<body>.+)$",
        re.I,
    ),
    re.compile(r"^(?:please\s+)?stop\s+remembering\s+(?:that\s+|about\s+)?(?P<body>.+)$", re.I),
]

# "Update my job to AI engineer" / "Change my current project to Bhishma"
_UPDATE_PATTERN = re.compile(
    r"^(?:please\s+)?(?:update|change|set)\s+my\s+(?P<subject>.+?)\s+to\s+(?P<value>.+)$",
    re.I,
)

# Phrases that look like commands but are questions about memory, not orders.
_QUESTION_PREFIX = re.compile(r"^(what|which|do you|can you tell|who|when|where|why|how)\b", re.I)


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    kind: CommandKind
    body: str
    category: MemoryCategory | None = None
    subject: str | None = None


def parse_command(message: str) -> ParsedCommand | None:
    """Recognise an explicit memory command, or return None to defer to the agent."""
    text = " ".join((message or "").strip().split())
    if not text or _QUESTION_PREFIX.match(text):
        return None

    # A trailing question mark means they are asking, not instructing.
    if text.endswith("?"):
        return None

    match = _UPDATE_PATTERN.match(text)
    if match:
        subject = match.group("subject").strip()
        value = _strip_trailing_punctuation(match.group("value"))
        if not value:
            return None
        return ParsedCommand(
            kind=CommandKind.update,
            body=f"{subject} is {value}",
            category=classify_category(f"{subject} {value}"),
            subject=subject,
        )

    for pattern in _REMEMBER_PATTERNS:
        match = pattern.match(text)
        if match:
            body = _strip_trailing_punctuation(match.group("body"))
            if not body:
                return None
            return ParsedCommand(
                kind=CommandKind.remember, body=body, category=classify_category(body)
            )

    for pattern in _FORGET_PATTERNS:
        match = pattern.match(text)
        if match:
            body = _strip_trailing_punctuation(match.group("body"))
            if not body:
                return None
            return ParsedCommand(kind=CommandKind.forget, body=body)

    return None


def _strip_trailing_punctuation(text: str) -> str:
    return text.strip().rstrip(".!,; ").strip()


# --- first person -> stored statement --------------------------------------

_PRONOUN_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^i'?m\b", re.I), "User is"),
    (re.compile(r"^i\s+am\b", re.I), "User is"),
    (re.compile(r"^i'?ve\b", re.I), "User has"),
    (re.compile(r"^i\s+have\b", re.I), "User has"),
    (re.compile(r"^i\s+will\b", re.I), "User will"),
    (re.compile(r"^i'?ll\b", re.I), "User will"),
    (re.compile(r"^my\b", re.I), "User's"),
    (re.compile(r"^i\b", re.I), "User"),
]

# Third-person agreement for the verbs that actually show up in these commands.
_VERB_AGREEMENT = {
    "prefer": "prefers", "like": "likes", "love": "loves", "hate": "hates",
    "want": "wants", "need": "needs", "know": "knows", "use": "uses",
    "work": "works", "study": "studies", "enjoy": "enjoys", "live": "lives",
    "read": "reads", "write": "writes", "build": "builds", "run": "runs",
    "speak": "speaks", "own": "owns", "plan": "plans", "dislike": "dislikes",
}


def to_statement(body: str) -> str:
    """Turn "I prefer Python" into "User prefers Python".

    A small, explicit transform rather than a grammar engine. Anything it does
    not recognise is stored close to verbatim, which is acceptable: the text is
    still the user's own words, only the pronoun perspective differs.
    """
    text = body.strip()
    if not text:
        return text

    for pattern, replacement in _PRONOUN_RULES:
        if pattern.match(text):
            text = pattern.sub(replacement, text, count=1)
            break
    else:
        # No leading pronoun: it is already a statement ("my name is..." handled
        # above, "Bhishma is my project" left as-is).
        return _capitalise(text)

    # Fix agreement for the verb that now follows "User".
    parts = text.split()
    if len(parts) >= 2 and parts[0] == "User":
        lowered = parts[1].lower()
        if lowered in _VERB_AGREEMENT:
            parts[1] = _VERB_AGREEMENT[lowered]
            text = " ".join(parts)

    # Remaining first-person pronouns inside the sentence.
    text = re.sub(r"\bmy\b", "their", text, flags=re.I)
    text = re.sub(r"\bme\b", "them", text, flags=re.I)
    return _capitalise(text)


def _capitalise(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


# --- category inference ----------------------------------------------------

_CATEGORY_KEYWORDS: list[tuple[MemoryCategory, tuple[str, ...]]] = [
    (MemoryCategory.preference, ("prefer", "rather", "favourite", "favorite", "like", "dislike", "hate")),
    (MemoryCategory.learning, ("learning", "studying", "course", "tutorial", "practising", "practicing")),
    (MemoryCategory.project, ("project", "building", "working on", "developing")),
    (MemoryCategory.career, ("job", "career", "work as", "working as", "employed", "engineer", "developer", "company")),
    (MemoryCategory.goal, ("goal", "want to become", "aim", "aspire", "plan to")),
    (MemoryCategory.technical_skill, ("skill", "experienced", "proficient", "expert in", "know how to")),
    (MemoryCategory.education, ("degree", "university", "college", "school", "graduated")),
    (MemoryCategory.habit, ("every day", "daily", "usually", "habit", "routine")),
    (MemoryCategory.interest, ("interested in", "hobby", "enjoy", "fan of")),
    (MemoryCategory.relationship, ("wife", "husband", "partner", "brother", "sister", "friend")),
]


def classify_category(text: str) -> MemoryCategory:
    """Pick a category from keywords. No model call.

    Order matters: "I prefer working on Python projects" is a preference, not a
    project, so preference is checked first.
    """
    lowered = f" {text.lower()} "
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return category
    return MemoryCategory.personal


def is_storable(body: str) -> bool:
    """Reject things that should never become one memory row.

    Notably a pasted log file: "remember this 50,000-character log" is not a
    durable fact about the person.
    """
    text = body.strip()
    if len(text) > MAX_CONTENT_LENGTH:
        return False
    if text.count("\n") > 2:
        return False
    return len(text) >= 3
