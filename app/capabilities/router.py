"""Combining message signals and store vocabulary into a decision.

Not a fallback chain. Every capability is decided independently from the
evidence for it, so a turn can use none, one, or several:

* **RAG** when the question is anchored in the user's documents — it names
  one of their projects, their name, or an identifier their files contain —
  or is a personal question whose terms live in the knowledge base.
* **MEMORY** when the user refers back to what they told Bhishma, states
  something durable about themselves, issues a memory command, or asks a
  personal question whose terms live in stored memories.
* **TOOLS** when the request needs live data, exact computation or an action.
* **DIRECT_LLM** when none of those apply.

Why no model decides this: asking Gemini "should I search?" would turn every
message into two chat requests, cost quota on the free tier, and still be
less predictable than rules a test can pin down. The expensive, semantic part
of retrieval still happens — *after* routing has decided it is worth doing.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.capabilities.models import CapabilityDecision, ToolGroup
from app.capabilities.signals import MessageSignals, extract_signals, stem
from app.capabilities.vocabulary import (
    KnowledgeVocabulary,
    MemoryVocabulary,
    RoutingVocabularyProvider,
)

logger = logging.getLogger(__name__)

# How far one store's overlap must exceed the other's before a personal
# question goes to that store alone. Below it, both are searched: the
# retrieval gates downstream still inject nothing irrelevant, so the cost of
# searching both is a request, while the cost of guessing wrong is an answer.
DOMINANCE = 0.5

# The assistant's own name is also the name of one of the user's projects.
# "Hi Bhishma, what is recursion?" must not search project documents, so the
# name only anchors when the message is plainly about the project.
_PROJECT_CUES = frozenset(
    stem(word)
    for word in (
        "project", "app", "application", "architecture", "stack", "codebase",
        "repo", "repository", "feature", "features", "technology", "technologies",
        "tech", "built", "build", "documentation", "docs", "design", "roadmap",
        "status", "code", "backend", "frontend", "database", "phase",
    )
)


_WORD = re.compile(r"[a-z0-9]+")


def is_specific_identifier(identifier: str) -> bool:
    """Whether an identifier is too specific to be anyone's vocabulary.

    The user's documents mention AI, FastAPI and Next.js — and so does every
    general question about them. Those must not make "What is FastAPI?" a
    question about the user. A property ID, an API route or a table name is
    different: nobody types `/api/v1/chat/stream` or `35658` except about the
    thing that has it.

    Found on the real index, where "Search today's AI news" and "Calculate 18%
    GST on 12,000" both anchored to documents through `ai` and `000`.
    """
    if identifier.isdigit():
        return len(identifier) >= 5
    if "/" in identifier or "_" in identifier:
        return True
    return len(identifier) >= 4 and any(char.isdigit() for char in identifier)


@dataclass(frozen=True)
class Anchors:
    """Evidence that a question concerns the user's documents."""

    kinds: tuple[str, ...] = ()
    terms: frozenset[str] = frozenset()


def coverage(tokens: frozenset[str], vocabulary: frozenset[str]) -> float:
    if not tokens:
        return 0.0
    return len(tokens & vocabulary) / len(tokens)


def find_anchors(
    signals: MessageSignals, knowledge: KnowledgeVocabulary, *, assistant_name: str = "bhishma"
) -> Anchors:
    kinds: list[str] = []
    terms: set[str] = set()
    assistant = stem(assistant_name)

    names = signals.tokens & knowledge.user_names
    if names:
        kinds.append("user_name")
        terms |= names

    entities = set(signals.tokens & knowledge.entity_terms)
    if assistant in entities and not (signals.doc_cue or signals.tokens & _PROJECT_CUES):
        entities.discard(assistant)
    # Word sequence only, so "Privy Stays?" still matches "privy stays".
    sequence = f" {' '.join(_WORD.findall(signals.text))} "
    for phrase in knowledge.entity_phrases:
        if f" {phrase} " in sequence:
            phrase_terms = {stem(word) for word in phrase.split()}
            if phrase_terms - {assistant} or signals.tokens & _PROJECT_CUES:
                entities |= phrase_terms & signals.tokens or phrase_terms
    if entities:
        kinds.append("entity_mention")
        terms |= entities

    matched = {
        identifier
        for identifier in signals.identifiers & knowledge.identifiers
        if is_specific_identifier(identifier)
    }
    if matched:
        kinds.append("identifier_match")
        terms |= {stem(identifier) for identifier in matched}

    return Anchors(kinds=tuple(kinds), terms=frozenset(terms))


def decide(
    signals: MessageSignals,
    *,
    anchors: Anchors,
    knowledge: KnowledgeVocabulary,
    memory: MemoryVocabulary | None,
    command: object | None = None,
    available_tools: frozenset[ToolGroup] = frozenset(),
) -> CapabilityDecision:
    """The pure core. Every branch appends the reason code that caused it."""
    reasons: list[str] = []
    use_memory = False
    use_rag = False
    memory_words = memory.words if memory is not None else frozenset()

    if command is not None:
        use_memory = True
        kind = getattr(getattr(command, "kind", None), "value", "command")
        reasons.append(f"memory_command_{kind}")

    if signals.broad_personal:
        use_memory = use_rag = True
        reasons.append("broad_personal")

    if anchors.kinds:
        use_rag = True
        reasons.extend(anchors.kinds)
        if anchors.terms & memory_words:
            use_memory = True
            reasons.append("memory_mentions_subject")

    if signals.about_user and signals.memory_cue:
        use_memory = True
        if signals.recall_cue:
            reasons.append("recall_cue")
        if signals.personal_statement:
            reasons.append("personal_statement")
        if signals.correction_cue:
            reasons.append("correction_cue")

    if signals.about_user and not signals.broad_personal and command is None:
        if signals.memory_cue:
            if signals.doc_cue:
                use_rag = True
                reasons.append("document_reference")
        elif not anchors.kinds:
            memory_share = coverage(signals.tokens, memory_words)
            knowledge_share = coverage(signals.tokens, knowledge.words)
            if memory_share > 0 and memory_share - knowledge_share >= DOMINANCE:
                use_memory = True
                reasons.append("memory_terms")
            elif knowledge_share > 0 and knowledge_share - memory_share >= DOMINANCE:
                use_rag = True
                reasons.append("knowledge_terms")
            else:
                use_memory = use_rag = True
                reasons.append("personal_question")
            if signals.doc_cue and not use_rag:
                use_rag = True
                reasons.append("document_reference")

    usable = frozenset(group for group in signals.tool_groups if group in available_tools)
    missing = frozenset(signals.tool_groups - usable)
    reasons.extend(signals.reasons)
    if missing:
        reasons.append("tool_unavailable")

    if not (use_memory or use_rag or signals.tool_groups):
        reasons.append("general_question")

    return CapabilityDecision(
        use_memory=use_memory,
        use_rag=use_rag,
        tool_groups=usable,
        unavailable_tools=missing,
        reasons=tuple(dict.fromkeys(reasons)),
    )


class CapabilityRouter:
    """Routes one message. Reads local vocabulary; never calls a provider."""

    def __init__(
        self,
        vocabulary: RoutingVocabularyProvider | None,
        *,
        available_tools: frozenset[ToolGroup] = frozenset(),
        assistant_name: str = "bhishma",
    ) -> None:
        self._vocabulary = vocabulary
        self.available_tools = frozenset(available_tools)
        self._assistant_name = assistant_name.lower()

    async def route(self, message: str, *, command: object | None = None) -> CapabilityDecision:
        signals = extract_signals(message)
        knowledge = (
            await self._vocabulary.knowledge()
            if self._vocabulary is not None
            else KnowledgeVocabulary()
        )
        anchors = find_anchors(signals, knowledge, assistant_name=self._assistant_name)

        # Memory vocabulary is a query, so it is read only when a decision
        # could depend on it.
        memory = None
        if self._vocabulary is not None and (signals.about_user or anchors.kinds):
            memory = await self._vocabulary.memory()

        return decide(
            signals,
            anchors=anchors,
            knowledge=knowledge,
            memory=memory,
            command=command,
            available_tools=self.available_tools,
        )
