"""Assembling the context for one turn.

    complete stored history
        ├── conversation summary        (older material, compressed)
        ├── conversation facts          (precise details, verbatim)
        └── recent turns                (raw, never compressed)
                    +
        relevant personal memories
        structured profile
                    ↓
              Bhishma agent

Deliberately independent of FastAPI, of the CLI and of the Agents SDK. It
takes a conversation id and a message and returns text plus a window; it can
be exercised without a web server, a model or a network.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.conversation.budget import MIN_RECENT_TOKENS, ContextBudget, allocate, fit, text_tokens
from app.conversation.maintenance import ConversationMaintenanceService, MaintenanceOutcome
from app.conversation.rendering import render_facts, render_summary
from app.conversation.repository import FactView
from app.conversation.schemas import ConversationSummaryData
from app.exceptions import BhishmaError
from app.knowledge.rendering import KnowledgeSelection, select_knowledge
from app.memory.normalization import normalize
from app.sessions.windowing import TokenBudgetWindow

logger = logging.getLogger(__name__)

# Facts short enough that filtering them is more effort than including them.
# Below this count every fact goes in, which avoids the failure where a
# relevance filter drops the one fact the question was about.
ALWAYS_INCLUDE_FACTS_BELOW = 8

# A fact must share at least this many distinguishing words with the question
# to be selected once filtering does kick in.
MIN_FACT_OVERLAP = 1


class MessageTooLargeError(BhishmaError):
    """The message alone will not fit inside the safe context ceiling.

    Raised rather than silently truncating. A quietly shortened question
    produces a confident answer to something the user did not ask, which is
    considerably worse than being told the message is too long.
    """

    user_message = (
        "That message is too long to answer in one turn. "
        "Please split it into smaller parts."
    )
    status_code = 400


@dataclass
class BuiltContext:
    """Everything one turn needs, plus an account of how it was assembled."""

    summary_block: str = ""
    facts_block: str = ""
    memory_block: str = ""
    profile_summary: str = ""
    knowledge_block: str = ""

    # Raw history is not materialised here: the session loads it. This is the
    # window it must obey, and the point below which messages are already
    # represented by the summary and need not be sent again.
    window: TokenBudgetWindow | None = None
    after_sequence: int = 0

    budget: ContextBudget | None = None
    maintenance: MaintenanceOutcome = field(default_factory=MaintenanceOutcome)

    summary_covered_through: int = 0
    facts_available: int = 0
    facts_used: int = 0
    estimated_context_tokens: int = 0
    knowledge: KnowledgeSelection = field(default_factory=KnowledgeSelection)

    @property
    def has_summary(self) -> bool:
        return bool(self.summary_block)

    def conversation_block(self) -> str:
        """The summary and facts blocks, joined for the system prompt."""
        parts = [part for part in (self.summary_block, self.facts_block) if part]
        return "\n".join(parts)


class ConversationContextBuilder:
    """Builds one turn's context, running summary maintenance when it is due."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        maintenance: ConversationMaintenanceService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._factory = session_factory
        self._maintenance = maintenance

    async def build(
        self,
        conversation_id: uuid.UUID,
        message: str,
        *,
        memory_block: str = "",
        profile_summary: str = "",
        knowledge: list | None = None,
    ) -> BuiltContext:
        """Assemble context, summarising first if the conversation needs it."""
        ceiling = self._settings.max_model_context_estimate
        if text_tokens(message) > ceiling:
            raise MessageTooLargeError()

        outcome = MaintenanceOutcome()
        if self._maintenance is not None and self._maintenance.enabled:
            # Lazy maintenance: this is the one place summarisation happens
            # during normal operation, and it happens before the model call
            # rather than after it.
            outcome = await self._maintenance.maintain(conversation_id)

        summary: ConversationSummaryData | None = None
        covered = 0
        facts: list[FactView] = []
        if self._maintenance is not None:
            stored = await self._maintenance.load(conversation_id)
            if stored is not None and stored.is_current_schema:
                summary = stored.data
                covered = stored.covered_through_sequence
            elif stored is not None:
                # A summary written under an older schema is not read. It is
                # left in place for a rebuild to replace rather than being
                # half-interpreted into this turn.
                logger.info(
                    "Ignoring summary for conversation %s written under schema v%d",
                    conversation_id,
                    stored.schema_version,
                )
            facts = await self._maintenance.facts(conversation_id)

        summary_text = render_summary(summary) if summary is not None else ""
        selected = select_facts(facts, message)
        facts_text = render_facts(selected)

        # Knowledge holds a share only when retrieval actually found
        # something. A question the documents cannot answer must not shrink
        # the raw window to reserve space for passages that do not exist.
        ranked = list(knowledge or [])
        budget = allocate(
            total=ceiling,
            message=message,
            has_summary=bool(summary_text),
            has_facts=bool(facts_text),
            has_memories=bool(memory_block),
            has_profile=bool(profile_summary),
            has_knowledge=bool(ranked),
        )

        # Selection happens against the allocated budget rather than a fixed
        # count: chunks range from two tokens to a hundred and forty, so
        # "inject five" is not a budget (§12).
        selection = select_knowledge(ranked, budget.knowledge)

        summary_text = fit(summary_text, min(budget.summary, self._settings.summary_max_tokens))
        facts_text = fit(facts_text, budget.facts)
        memory_text = fit(memory_block, budget.memories)
        profile_text = fit(profile_summary, budget.profile)

        # Whatever the sections did not use goes back to raw history rather
        # than being left on the table.
        spare = (
            (budget.summary - text_tokens(summary_text))
            + (budget.facts - text_tokens(facts_text))
            + (budget.memories - text_tokens(memory_text))
            + (budget.profile - text_tokens(profile_text))
            + (budget.knowledge - selection.tokens)
        )
        recent_tokens = max(MIN_RECENT_TOKENS, budget.recent + max(0, spare))
        # Never larger than the configured history budget: this phase is about
        # spending the budget better, not about quietly raising it.
        recent_tokens = min(recent_tokens, self._settings.max_history_tokens)

        built = BuiltContext(
            summary_block=summary_text,
            facts_block=facts_text,
            memory_block=memory_text,
            profile_summary=profile_text,
            knowledge_block=selection.block,
            knowledge=selection,
            window=TokenBudgetWindow(
                max_tokens=recent_tokens,
                max_items=self._settings.max_history_messages,
            ),
            # Messages the summary already represents are not sent again.
            # Sending both would pay twice for the same material and give the
            # model two accounts of it to reconcile.
            after_sequence=covered,
            budget=budget,
            maintenance=outcome,
            summary_covered_through=covered,
            facts_available=len(facts),
            facts_used=len(selected),
        )
        built.estimated_context_tokens = (
            budget.instructions
            + budget.current_message
            + text_tokens(summary_text)
            + text_tokens(facts_text)
            + text_tokens(memory_text)
            + text_tokens(profile_text)
            + selection.tokens
            + recent_tokens
        )
        return built


def select_facts(facts: list[FactView], message: str) -> list[FactView]:
    """Choose which conversation facts this turn needs.

    Lexical, and deliberately so. Embedding conversation facts would mean a
    request per turn for a handful of short strings whose whole value is that
    they are verbatim — the cost is real and the benefit is not.

    Two rules do most of the work: a pinned fact is always included, because
    pinning is the statement that it applies regardless of the question; and
    when there are few enough facts to fit anyway, all of them go in, because
    a filter that drops the one relevant fact is worse than no filter.
    """
    if not facts:
        return []

    pinned = [fact for fact in facts if fact.pinned]
    rest = [fact for fact in facts if not fact.pinned]

    if len(facts) <= ALWAYS_INCLUDE_FACTS_BELOW:
        return facts

    words = _words(message)
    scored: list[tuple[float, FactView]] = []
    for fact in rest:
        overlap = len(words & _words(fact.content))
        if overlap >= MIN_FACT_OVERLAP:
            scored.append((overlap + fact.importance, fact))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    chosen = [fact for _, fact in scored[: ALWAYS_INCLUDE_FACTS_BELOW]]

    # Original order, so the block reads chronologically rather than by score.
    keep = {fact.id for fact in pinned} | {fact.id for fact in chosen}
    return [fact for fact in facts if fact.id in keep]


def _words(text: str) -> set[str]:
    return {word for word in normalize(text).split() if len(word) > 2}
