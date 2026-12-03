"""What the user's own stores contain, in the shape routing needs.

Routing has to know that "Orion" is one of the user's projects, that
`/api/v1/chat/stream` appears in their documents and that "Pavan" is their
name — otherwise every such question looks general. All of that is already in
the local database, so it is read from there. No provider is contacted.

The knowledge vocabulary is cached against a cheap signature of the index
(chunk count and newest update), so an ordinary turn pays one aggregate query.
Memory vocabulary is read only when a message is personal enough to need it.

Vocabulary holds tokens, not text, and is never logged.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.capabilities.signals import stem, stemmed_words
from app.config import Settings
from app.database.database import session_scope
from app.knowledge.repository import KnowledgeIndexRepository
from app.knowledge.text import STOPWORDS, fold, identifiers

logger = logging.getLogger(__name__)

# The most memories read to build memory vocabulary. Routing asks "does any
# stored fact mention this?", and the most important facts are listed first.
MEMORY_VOCABULARY_LIMIT = 200

# File-name words that describe a folder's organisation rather than naming a
# project: `projects/other-projects.md` names nothing.
_GENERIC_ENTITY_WORDS = frozenset(
    {
        "other", "misc", "miscellaneous", "notes", "note", "project", "projects",
        "index", "readme", "general", "overview", "draft", "old", "new", "list",
        "ideas", "idea", "personal", "work", "the", "and", "my",
    }
)

_NAME_LINE = re.compile(
    r"^\s*(?:[-*+]\s*)?(?:\*\*|__)?(?:full\s+|preferred\s+|legal\s+)?name(?:\*\*|__)?"
    r"\s*:\s*(?:\*\*|__)?(?P<value>[^\n(]+)",
    re.IGNORECASE | re.MULTILINE,
)
_ALIAS = re.compile(
    r"\b(?:goes by|go by|known as|nickname(?:\s*:)?|also called)\s+[\"']?"
    r"(?P<value>[A-Z][A-Za-z'-]+)"
)
_NAME_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


@dataclass(frozen=True)
class KnowledgeVocabulary:
    entity_terms: frozenset[str] = frozenset()
    entity_phrases: tuple[str, ...] = ()
    identifiers: frozenset[str] = frozenset()
    words: frozenset[str] = frozenset()
    user_names: frozenset[str] = frozenset()
    documents: int = 0


@dataclass(frozen=True)
class MemoryVocabulary:
    words: frozenset[str] = frozenset()
    memories: int = 0


def _name_tokens(value: str, *, assistant_name: str) -> set[str]:
    found = set()
    for raw in _NAME_WORD.findall(value):
        token = fold(raw)
        if len(token) >= 3 and token not in STOPWORDS and token != assistant_name:
            found.add(stem(token))
    return found


def build_knowledge_vocabulary(
    rows: Iterable[tuple[str, str, str, list, str]],
    *,
    entity_categories: Iterable[str],
    aliases: Iterable[str] = (),
    assistant_name: str = "bhishma",
) -> KnowledgeVocabulary:
    """Rows are `(relative_path, stem, category, heading_path, content)`."""
    entity_categories = {fold(category) for category in entity_categories}
    entity_terms: set[str] = set()
    entity_phrases: set[str] = set()
    found_identifiers: set[str] = set()
    vocabulary: set[str] = set()
    names: set[str] = set()
    documents: set[str] = set()

    for alias in aliases:
        names |= _name_tokens(alias, assistant_name=assistant_name)

    for relative_path, file_stem, category, heading_path, content in rows:
        documents.add(relative_path)
        headings = [str(heading) for heading in (heading_path or [])]
        heading_text = " ".join(headings)
        vocabulary |= stemmed_words(f"{file_stem} {category} {heading_text} {content}")
        found_identifiers |= identifiers(f"{heading_text}\n{content}")

        if fold(category) in entity_categories:
            for part in re.split(r"[-_.\s]+", fold(file_stem)):
                if len(part) >= 3 and part not in _GENERIC_ENTITY_WORDS:
                    entity_terms.add(stem(part))
            if headings:
                title_words = re.findall(r"[a-z0-9]+", fold(headings[0]))
                if 1 < len(title_words) <= 5 and not set(title_words) <= _GENERIC_ENTITY_WORDS:
                    entity_phrases.add(" ".join(title_words))

        if fold(category) == "profile":
            for match in _NAME_LINE.finditer(content):
                names |= _name_tokens(match.group("value"), assistant_name=assistant_name)
            for match in _ALIAS.finditer(content):
                names |= _name_tokens(match.group("value"), assistant_name=assistant_name)
            if headings and fold(headings[-1]) in {"name", "full name"}:
                first_line = content.strip().splitlines()[0] if content.strip() else ""
                names |= _name_tokens(first_line, assistant_name=assistant_name)

    return KnowledgeVocabulary(
        entity_terms=frozenset(entity_terms),
        entity_phrases=tuple(sorted(entity_phrases)),
        identifiers=frozenset(found_identifiers),
        words=frozenset(vocabulary),
        user_names=frozenset(names),
        documents=len(documents),
    )


class RoutingVocabularyProvider:
    """Loads and caches vocabulary. Never raises: routing on an empty
    vocabulary is a worse decision, not a failed turn."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
        *,
        memories=None,
        settings: Settings,
        assistant_name: str = "bhishma",
    ) -> None:
        self._factory = session_factory
        self._memories = memories
        self._settings = settings
        self._assistant_name = fold(assistant_name)
        self._cached: tuple[object, KnowledgeVocabulary] | None = None

    async def knowledge(self) -> KnowledgeVocabulary:
        try:
            async with session_scope(self._factory) as session:
                repository = KnowledgeIndexRepository(session)
                signature = await repository.index_signature()
                if self._cached is not None and self._cached[0] == signature:
                    return self._cached[1]
                rows = await repository.routing_rows()
        except Exception:  # noqa: BLE001 - routing must never fail a turn
            logger.warning("Routing vocabulary unavailable; routing without knowledge terms")
            return KnowledgeVocabulary()

        vocabulary = build_knowledge_vocabulary(
            rows,
            entity_categories=self._settings.routing_entity_categories,
            aliases=self._settings.user_aliases,
            assistant_name=self._assistant_name,
        )
        self._cached = (signature, vocabulary)
        return vocabulary

    async def memory(self) -> MemoryVocabulary:
        if self._memories is None:
            return MemoryVocabulary()
        try:
            views = await self._memories.list(limit=MEMORY_VOCABULARY_LIMIT)
        except Exception:  # noqa: BLE001 - routing must never fail a turn
            logger.warning("Memory vocabulary unavailable; routing without memory terms")
            return MemoryVocabulary()
        tokens: set[str] = set()
        for view in views:
            tokens |= stemmed_words(view.content)
        return MemoryVocabulary(words=frozenset(tokens), memories=len(views))
