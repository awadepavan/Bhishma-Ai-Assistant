"""Is this request meaningfully about the user at all?

Bhishma is one person's assistant, not a general chatbot. This guard runs
*before* the capability decision, so a question about football scores costs no
memory query, no embedding, no tool call and no chat request.

Scope and capability answer different questions, and conflating them is the
mistake this module exists to avoid:

    scope       "is this request about the user's world?"
    capability  "what do I need in order to answer it?"

"Explain chunking for the RAG I'm learning" is IN_SCOPE and DIRECT_LLM: the
answer is general knowledge, but the request supports the user's own learning.

Which error is expensive
------------------------
A false rejection is far worse than a false acceptance: refusing a genuine
follow-up makes the assistant useless, while answering one extra general
question costs a single request. So the guard is a *narrow, high-precision
refusal*, not a membership test. It asks for positive evidence that a request
belongs to another world — geography, politics, sport, celebrity, fiction,
cooking, trivia, or live data with nothing tying it to the user — and lets
everything else through.

Evidence that keeps a request in scope comes from three cheap, local places:
the message itself (first person, the user's name, a project, an identifier
from their files), the words of the last few messages in this conversation,
and the vocabulary of their own documents and memories.
"""

from __future__ import annotations

import logging
import re
from enum import Enum

from pydantic import BaseModel, ConfigDict

from app.capabilities.models import ToolGroup
from app.capabilities.router import find_anchors
from app.capabilities.signals import MessageSignals, extract_signals, stemmed_words
from app.capabilities.vocabulary import (
    KnowledgeVocabulary,
    MemoryVocabulary,
    RoutingVocabularyProvider,
)

logger = logging.getLogger(__name__)

# The whole refusal. Short on purpose: a long explanation of what Bhishma will
# not do is itself the kind of answer nobody asked for.
SCOPE_RESPONSE = (
    "I'm Bhishma, your personal AI assistant. I only answer questions related "
    "to you, your work, projects, learning, goals, or information you've "
    "shared with me."
)

# How many recent messages establish conversation context for scope. Enough to
# carry "I'm studying Pydantic" into "What is BaseModel?", small enough that a
# topic three subjects ago cannot keep an unrelated question alive.
CONVERSATION_WINDOW = 6


# Evidence strong enough to overturn a category. Sharing a word with the
# user's documents or memories is not: found live, where "write a random story
# about a dragon" was let through because one stored memory happened to
# contain a matching word. A fiction request is never the user's work, however
# familiar its vocabulary. Live data is the one case weak evidence can rescue,
# because "the weather in Tokyo" really does become theirs once Tokyo is
# something they have told Bhishma about.
STRONG_EVIDENCE = frozenset(
    {
        "memory_command",
        "personal_reference",
        "user_subject",
        "conversation_continuity",
        "about_the_assistant",
    }
)


class Scope(str, Enum):
    IN_SCOPE = "in_scope"
    OUT_OF_SCOPE = "out_of_scope"


class ScopeDecision(BaseModel):
    """Whether a request belongs to the user's world, and what said so."""

    model_config = ConfigDict(frozen=True)

    scope: Scope = Scope.IN_SCOPE
    # A short code such as `personal_reference` or `general_knowledge_topic`.
    # Never message text, so a decision is always safe to log.
    reason: str = "default"

    @property
    def in_scope(self) -> bool:
        return self.scope is Scope.IN_SCOPE

    @property
    def blocked(self) -> bool:
        return not self.in_scope


# --- what belongs to another world -------------------------------------------
#
# Each pattern is a *category* of request that has nothing to do with running
# one person's working life. Deliberately narrow: "why is the sky blue?" and
# "explain recursion" are not here, because a learning assistant should answer
# them.

OUT_OF_DOMAIN: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "geography_or_civics",
        re.compile(
            r"\b(?:capital|population|currency|area|border|continent|time zone)\s+of\b"
            r"|\b(?:president|prime minister|king|queen|governor|mayor|chancellor)\s+of\b"
            r"|\bwho (?:is|was) the (?:president|prime minister|king|queen|ceo)\b"
            r"|\bhow (?:far|big|tall) is (?:the )?[a-z]+\b"
        ),
    ),
    (
        "history_or_trivia",
        re.compile(
            r"\bhistory of\b|\bancient\b|\bempire\b|\bdynasty\b|\bworld war\b"
            r"|\bwho (?:invented|discovered|founded|wrote|painted|composed)\b"
            r"|\bwhen (?:did|was) .*\b(?:born|die|founded|invented|built)\b"
        ),
    ),
    (
        "sport_or_entertainment",
        re.compile(
            r"\b(?:football|cricket|basketball|tennis|match|tournament|world cup|"
            r"olympics|premier league|ipl)\b"
            r"|\bwho won\b|\bfinal score\b"
            r"|\b(?:movie|film|actor|actress|singer|song|album|netflix|celebrity|"
            r"tv show|series finale)\b"
        ),
    ),
    (
        "creative_request",
        re.compile(
            r"\bwrite (?:me )?(?:a|an|some)\s+(?:story|poem|song|joke|novel|"
            r"screenplay|fan ?fiction)\b"
            r"|\btell me a joke\b|\bmake up a story\b|\babout a dragon\b"
        ),
    ),
    (
        "cooking_or_lifestyle",
        re.compile(
            r"\brecipe\b|\bhow (?:do i|to) (?:cook|bake|fry|roast|brew)\b"
            r"|\bhoroscope\b|\bzodiac\b|\blottery numbers\b"
        ),
    ),
)

# Live data about the outside world. These need something tying them to the
# user — "the place I'm visiting", or a conversation that just named it —
# because "what is the weather in Tokyo?" on its own is a weather app.
LIVE_GROUPS = frozenset({ToolGroup.weather, ToolGroup.web_search, ToolGroup.actions})

# Words that point at something already said. "What does this error mean?"
# carries no subject of its own; the previous message is its subject.
_ANAPHORA = re.compile(
    r"\b(?:there|that|this|those|these|it|its|the error|the issue|the bug|"
    r"the file|the code|the problem|the same|he|she|they|them|instead|again)\b"
)

# Recall aimed at Bhishma itself. The router's recall cues include bare time
# words like "yesterday" and "earlier", which are useful for choosing memory
# but say nothing about scope — "who won yesterday's football match?" is not
# about the user. Only recall that addresses the assistant counts here.
_ASSISTANT_RECALL = re.compile(
    r"\bremember(?:ed)?\b|\btold you\b|\basked you\b|\byou (?:know|mentioned|said)\b"
    r"|\bsaved\b|\bstored\b|\bnoted\b|\byou know about me\b"
)

# Talking to Bhishma about Bhishma. Always in scope: "what can you do?" is a
# question about the user's own assistant.
_ABOUT_THE_ASSISTANT = re.compile(
    r"\byou\b.*\b(?:do|know|remember|help|are|can)\b|\bwho are you\b|\bwhat are you\b"
)


def _category(text: str) -> str | None:
    for name, pattern in OUT_OF_DOMAIN:
        if pattern.search(text):
            return name
    return None


class ScopeGuard:
    """Decides scope from local signals only. Never calls a provider."""

    def __init__(
        self,
        vocabulary: RoutingVocabularyProvider | None,
        *,
        enabled: bool = True,
        assistant_name: str = "bhishma",
    ) -> None:
        self._vocabulary = vocabulary
        self.enabled = enabled
        self._assistant_name = assistant_name.lower()

    async def evaluate(
        self,
        message: str,
        *,
        command: object | None = None,
        conversation_words: frozenset[str] = frozenset(),
        has_history: bool = False,
    ) -> ScopeDecision | None:
        """None means the guard is switched off and nothing should change."""
        if not self.enabled:
            return None
        try:
            signals = extract_signals(message)
            knowledge = (
                await self._vocabulary.knowledge()
                if self._vocabulary is not None
                else KnowledgeVocabulary()
            )
            evidence = self._evidence(
                signals,
                knowledge=knowledge,
                command=command,
                conversation_words=conversation_words,
                has_history=has_history,
            )
            if evidence is None and signals.tool_groups & LIVE_GROUPS:
                # Only now is a memory query worth making: a live request with
                # nothing else tying it to the user, where a stored fact is the
                # last place that could.
                memory = (
                    await self._vocabulary.memory()
                    if self._vocabulary is not None
                    else MemoryVocabulary()
                )
                if signals.tokens & memory.words:
                    evidence = "remembered_topic"
            return decide_scope(signals, evidence=evidence)
        except Exception:  # noqa: BLE001 - the guard must never fail a turn
            logger.warning("Scope guard failed; treating the request as in scope")
            return ScopeDecision(reason="guard_unavailable")

    def _evidence(
        self,
        signals: MessageSignals,
        *,
        knowledge: KnowledgeVocabulary,
        command: object | None,
        conversation_words: frozenset[str],
        has_history: bool,
    ) -> str | None:
        """The first reason this request belongs to the user, or None."""
        if command is not None:
            return "memory_command"
        if signals.about_user or signals.doc_cue or _ASSISTANT_RECALL.search(signals.text):
            # `about_user`, not `first_person`: other people use Bhishma to ask
            # about Pavan, and they write "he" and "his" rather than "I" and
            # "my". Refusing those would make the assistant useless to its
            # second audience.
            return "personal_reference"
        if find_anchors(signals, knowledge, assistant_name=self._assistant_name).kinds:
            return "user_subject"
        if signals.tokens & knowledge.words:
            return "known_topic"
        if has_history and (
            _ANAPHORA.search(signals.text) or (signals.tokens & conversation_words)
        ):
            # A follow-up inherits the scope of what it follows. This is what
            # keeps "What is BaseModel?" alive after "I'm studying Pydantic".
            return "conversation_continuity"
        if _ABOUT_THE_ASSISTANT.search(signals.text):
            return "about_the_assistant"
        return None


def decide_scope(signals: MessageSignals, *, evidence: str | None) -> ScopeDecision:
    """The pure rule.

    Strong evidence admits anything. Weak evidence — a word shared with the
    user's documents or memories — admits a live request but cannot make
    another world's question theirs.
    """
    strong = evidence in STRONG_EVIDENCE

    category = _category(signals.text)
    if category is not None:
        if strong:
            return ScopeDecision(scope=Scope.IN_SCOPE, reason=evidence or "default")
        return ScopeDecision(scope=Scope.OUT_OF_SCOPE, reason=category)

    if evidence is not None:
        return ScopeDecision(scope=Scope.IN_SCOPE, reason=evidence)

    if signals.tool_groups & LIVE_GROUPS:
        # Live data with nothing connecting it to the user.
        return ScopeDecision(scope=Scope.OUT_OF_SCOPE, reason="live_request_without_context")

    # Everything else is allowed through. A general technical or conceptual
    # question is usually the user's learning, and refusing one wrongly costs
    # far more than answering it.
    return ScopeDecision(scope=Scope.IN_SCOPE, reason="general_support")


def conversation_vocabulary(texts) -> frozenset[str]:
    """Stemmed content words of the recent conversation, for continuity."""
    words: set[str] = set()
    for text in texts:
        words |= stemmed_words(text or "")
    return frozenset(words)
