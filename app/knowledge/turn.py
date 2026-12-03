"""Knowledge retrieval as one chat turn uses it.

The thin layer between `KnowledgeRetriever`, which ranks, and the chat
service, which has a budget and a prompt to fill. It exists so orchestration
never has to know how retrieval fails, and retrieval never has to know what a
turn is.

Three rules shape it:

* **Never raise.** A knowledge base is an enhancement. An empty index, a dead
  embedding provider, a corrupt vector — every one of them ends with the turn
  answering as it did before Step 6, not with a failed reply.
* **One search per turn.** Retrieval happens once, in context preparation, and
  the selected chunks are reused for the rest of the turn (§27).
* **Never sync.** Chat reads the index that exists. A turn that quietly
  re-embedded the knowledge base would spend quota nobody asked it to (§37).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.config import Settings
from app.exceptions import BhishmaError
from app.knowledge.retrieval import KnowledgeRetriever, KnowledgeSearchResult
from app.knowledge.text import identifiers, symbols, words

logger = logging.getLogger(__name__)

# Messages that are conversational rather than questions. Retrieval on these
# would spend an embedding request to discover that nothing is relevant, which
# the relevance threshold would then confirm.
#
# Deliberately a short literal list rather than a classifier. §9 rules out
# asking a model whether to search; this is the opposite extreme, and it only
# has to catch the handful of things people actually type on their own.
SOCIAL_MESSAGES = frozenset(
    {
        "hi", "hey", "hello", "yo", "sup", "hiya",
        "thanks", "thank you", "thanks!", "ty", "cheers", "nice", "great",
        "ok", "okay", "k", "cool", "got it", "sure", "yes", "no", "yep", "nope",
        "bye", "goodbye", "good night", "goodnight", "morning", "good morning",
        "please", "sorry", "np", "no problem", "welcome",
    }
)


# Markers saying the message is *about the subject of the knowledge base*,
# which is precisely what that knowledge base holds. Every one of these is a
# stopword — they carry no lexical signal — but their presence is the signal.
#
# Both persons, because Bhishma has two audiences. Pavan asks "what do I know
# about X"; somebody else asks "what does he know about X". The knowledge base
# is the right place to look in both cases.
#
# "You" is excluded: it refers to Bhishma, not to the person being asked about.
PERSONAL_MARKERS = frozenset(
    {
        "i", "im", "me", "my", "mine", "myself", "we", "us", "our", "ours",
        "he", "him", "his", "himself",
    }
)


@dataclass
class KnowledgeTurnResult:
    """What retrieval produced for one turn, and how it went.

    Counts, paths and headings. Never a passage — this object is logged, and
    the knowledge base is the user's private writing (§56).
    """

    results: list[KnowledgeSearchResult] = field(default_factory=list)

    performed: bool = False
    skipped_reason: str | None = None

    mode: str = "hybrid"
    candidates: int = 0
    semantic_available: bool = False
    fallback_reason: str | None = None
    query_embedding_requests: int = 0
    query_embedding_cached: bool = False

    @property
    def found(self) -> int:
        return len(self.results)

    def log_fields(self) -> dict[str, object]:
        return {
            "knowledge_performed": self.performed,
            "knowledge_mode": self.mode,
            "knowledge_candidates": self.candidates,
            "knowledge_results": self.found,
            "knowledge_embeddings": self.query_embedding_requests,
        }


class KnowledgeTurnRetriever:
    """Runs at most one knowledge search per turn, and never fails a turn."""

    def __init__(
        self,
        retriever: KnowledgeRetriever | None,
        *,
        settings: Settings,
    ) -> None:
        self._retriever = retriever
        self._settings = settings

    @property
    def enabled(self) -> bool:
        return (
            self._retriever is not None
            and self._settings.knowledge_retrieval_enabled
        )

    async def retrieve(
        self, message: str, *, command_handled: bool = False
    ) -> KnowledgeTurnResult:
        """Rank knowledge for this message, or explain why nothing was tried."""
        outcome = KnowledgeTurnResult()

        skip = self._skip_reason(message, command_handled=command_handled)
        if skip is not None:
            outcome.skipped_reason = skip
            outcome.mode = "skipped"
            return outcome

        assert self._retriever is not None
        # §60: a config switch can force the quota-free path without touching
        # the frontend, which is how the exhausted-quota behaviour gets tested
        # against the real index.
        semantic = self._settings.knowledge_retrieval_mode.strip().lower() != "lexical"

        try:
            results = await self._retriever.search(
                message,
                limit=self._settings.knowledge_context_candidates,
                semantic=semantic,
                min_score=self._floor_for(message),
            )
        except BhishmaError as exc:
            # An unusable query (empty, enormous) or a database problem. The
            # turn continues without knowledge rather than failing: a degraded
            # answer beats no answer, which is the rule memory already follows.
            logger.info("Knowledge retrieval unavailable: %s", type(exc).__name__)
            outcome.skipped_reason = "retrieval_error"
            outcome.mode = "unavailable"
            return outcome
        except Exception:  # noqa: BLE001 - knowledge must never break a reply
            logger.exception("Unexpected knowledge retrieval failure")
            outcome.skipped_reason = "retrieval_error"
            outcome.mode = "unavailable"
            return outcome

        diagnostics = self._retriever.last_diagnostics
        outcome.results = results
        outcome.performed = True
        outcome.mode = diagnostics.mode
        outcome.candidates = diagnostics.candidates_considered
        outcome.semantic_available = diagnostics.semantic_available
        outcome.query_embedding_requests = diagnostics.query_embedding_requests
        outcome.query_embedding_cached = diagnostics.query_embedding_cached
        if diagnostics.semantic_failure is not None:
            # §7: an embedding outage is not a chat outage. The mode already
            # says "lexical (fallback)"; this says why, for the debug view.
            outcome.fallback_reason = diagnostics.semantic_failure.value
        return outcome

    def skipped(
        self, message: str, *, command_handled: bool = False, reason: str = "not_required"
    ) -> KnowledgeTurnResult:
        """The account of a turn that routing decided does not need knowledge.

        A more specific reason still wins when one applies. "hello" reports
        `social_message` rather than `not_required`, because that is the more
        useful explanation — and it keeps the diagnostics meaning exactly what
        they meant before routing existed.
        """
        outcome = KnowledgeTurnResult(mode="skipped")
        outcome.skipped_reason = (
            self._skip_reason(message, command_handled=command_handled) or reason
        )
        return outcome

    def _floor_for(self, message: str) -> float | None:
        """The relevance floor for this query, or None for the configured one.

        Broad personal questions get a lower floor, and the reason is
        arithmetic rather than preference. "What do you know about me?" and
        "Who am I?" contain no content words at all, so the lexical component
        is zero *by construction* — not because nothing matches, but because
        there is nothing to match with. That structurally removes 30% of the
        available weight, and the remaining score cannot reach a threshold
        calibrated on queries that can use all of it.

        Measured on the real index: both questions rank
        `profile/personal.md > Basic Information` first, at 0.143 and 0.138,
        against a 0.15 floor. The ranking was right and the threshold was
        comparing across two different scales.

        The floor is relaxed, never removed, and the query-signal gate is
        untouched — which is what still excludes an off-topic question.
        Verified: "What is the capital of France?" returns nothing even with
        no floor at all, because that gate catches it first.
        """
        if _is_broad_personal(message):
            return 0.0
        return None

    def _skip_reason(self, message: str, *, command_handled: bool) -> str | None:
        """Why this turn should not search at all, or None to go ahead."""
        if self._retriever is None:
            return "no_retriever"
        if not self._settings.knowledge_retrieval_enabled:
            return "disabled"
        if command_handled:
            # §28: "remember that I prefer Python" was already carried out
            # deterministically. The reply is a one-line confirmation, and
            # searching documents for it would spend quota on nothing.
            return "memory_command"

        text = message.strip()
        if not text:
            return "empty_query"
        if text.casefold().rstrip(".!?") in SOCIAL_MESSAGES:
            # §43: "hello" must not produce a dump of personal documents.
            return "social_message"
        if not _has_searchable_terms(text):
            return "no_searchable_terms"
        return None


def _is_broad_personal(text: str) -> bool:
    """A question about the user with nothing specific to match on.

    "What do you know about me?" rather than "What backend does Orion use?".
    The distinguishing feature is the absence of content words combined with a
    first-person marker: the question is on-topic for the entire knowledge
    base, which is exactly why no single passage stands out.
    """
    if identifiers(text):
        return False
    if any(any(char.isalpha() for char in token) for token in words(text)):
        return False
    return bool(PERSONAL_MARKERS & set(symbols(text)))


def _has_searchable_terms(text: str) -> bool:
    """Whether the message contains anything the knowledge base could match.

    Three ways to qualify, and the third exists because the first two got it
    wrong on a real question.

    A live turn showed "What is 2 + 2?" pulling 268 tokens about the user's
    learning style into the prompt: it reduces to two bare digits once
    stopwords are removed, so it has no lexical signal, and the embedding of
    such a content-free query still landed close enough to an unrelated
    section to clear the relevance gate. The answer was still "4", but the
    passage had no business being there.

    The first fix — require an alphabetic content word — also skipped
    "What do you know about me?", which is the single most obviously
    knowledge-shaped question a person can ask. Every word in it is a
    stopword, so it reduces to nothing at all, exactly like the arithmetic.
    No purely lexical rule separates the two: both have zero content words.

    What separates them is that one is *about the user*. A first-person
    marker is a stopword by design — it cannot help rank anything — but its
    presence is a reliable, deterministic signal that the knowledge base is
    the right place to look. That is the third rule, and it is what makes
    this narrow enough to keep.
    """
    if identifiers(text):
        return True
    if any(any(char.isalpha() for char in token) for token in words(text)):
        return True
    # Checked against the raw symbols, not `words`, which strips these.
    return bool(PERSONAL_MARKERS & set(symbols(text)))
