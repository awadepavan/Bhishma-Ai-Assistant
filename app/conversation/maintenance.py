"""Deciding when to summarise, and doing it safely.

Kept out of `ChatService` deliberately. Chat orchestrates one turn; this
decides whether a conversation's older half needs compressing, which is a
different concern with a different failure mode — one that must never take a
chat turn down with it.

**When it runs.** Lazily, at the start of a turn, and only when the
unsummarised material has passed the trigger. There is no background worker in
this project and the spec does not add one, so the honest choice is between
paying the latency after the turn that crosses the threshold or before the
turn that follows it. Doing it *before the next turn* is better: summarising
after a completed response delays nothing the user is waiting for on that turn
but still occupies the process, and if the user never sends another message the
work was pure waste. Doing it lazily means an occasional slower first token on
one turn in perhaps thirty, and nothing at all on the rest.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.conversation.repository import (
    ConversationFactRepository,
    ConversationSummaryRepository,
    NewFact,
    SummaryView,
    max_sequence,
)
from app.conversation.schemas import ConversationSummaryData, has_identifier
from app.conversation.summariser import InvalidSummaryError, Summariser, SummaryRequest
from app.database.database import session_scope
from app.database.repositories.messages import MessageRepository
from app.exceptions import BhishmaError
from app.sessions.windowing import estimate_tokens

logger = logging.getLogger(__name__)

# How long a single transcript handed to the summariser may get. A checkpoint
# that fell far behind (a long conversation with summarisation disabled, then
# re-enabled) must not turn into one enormous request; it catches up over
# several checkpoints instead.
MAX_TRANSCRIPT_TOKENS = 6000

# Roles worth summarising. Tool plumbing is internal detail, and a
# `function_call_output` full of memory JSON in the transcript would invite the
# summariser to write memory internals into the summary.
_SUMMARISABLE_ROLES = ("user", "assistant")


@dataclass(frozen=True, slots=True)
class SummaryRange:
    """The slice of a conversation one checkpoint will cover."""

    start: int
    end: int
    message_count: int
    estimated_tokens: int


@dataclass
class MaintenanceOutcome:
    """What a maintenance attempt did. Counts and state, never content."""

    attempted: bool = False
    succeeded: bool = False
    requests: int = 0
    covered_through: int = 0
    messages_covered: int = 0
    facts_recorded: int = 0
    reason: str = ""

    @property
    def failed(self) -> bool:
        return self.attempted and not self.succeeded


@dataclass
class SummaryDiagnostics:
    """Process-wide counters, so summarisation cost is separable from chat.

    A summary request and a chat request come from the same quota and look
    identical in a provider dashboard. Counting them apart here is the only
    way to answer "what does a long conversation actually cost".
    """

    maintenance_requests: int = 0
    maintenance_successes: int = 0
    maintenance_failures: int = 0
    invalid_outputs: int = 0
    messages_summarised: int = 0
    facts_recorded: int = 0
    checkpoints: list[str] = field(default_factory=list, repr=False)

    def render(self) -> str:
        return (
            f"summary maintenance requests: {self.maintenance_requests}\n"
            f"  succeeded: {self.maintenance_successes}\n"
            f"  failed:    {self.maintenance_failures} "
            f"({self.invalid_outputs} rejected as invalid)\n"
            f"  messages summarised: {self.messages_summarised}\n"
            f"  conversation facts recorded: {self.facts_recorded}"
        )


class ConversationMaintenanceService:
    """Creates and extends conversation summaries."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        summariser: Summariser | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._factory = session_factory
        self._settings = settings or get_settings()
        self._summariser = summariser
        self.diagnostics = SummaryDiagnostics()

    @property
    def enabled(self) -> bool:
        return self._summariser is not None

    @property
    def summariser_name(self) -> str | None:
        return self._summariser.name if self._summariser is not None else None

    # -- reading ------------------------------------------------------------

    async def load(self, conversation_id: uuid.UUID) -> SummaryView | None:
        async with session_scope(self._factory) as session:
            return await ConversationSummaryRepository(session).get(conversation_id)

    async def facts(self, conversation_id: uuid.UUID):
        async with session_scope(self._factory) as session:
            return await ConversationFactRepository(session).list(conversation_id)

    # -- deciding -----------------------------------------------------------

    async def plan(self, conversation_id: uuid.UUID) -> SummaryRange | None:
        """The range to summarise now, or None if nothing needs doing."""
        async with session_scope(self._factory) as session:
            summary = await ConversationSummaryRepository(session).get(conversation_id)
            covered = summary.covered_through_sequence if summary else 0
            messages = await MessageRepository(session).list_items(conversation_id)

        return self._plan_from(messages, covered)

    def _plan_from(self, messages, covered: int) -> SummaryRange | None:
        uncovered = [
            message
            for message in messages
            if message.sequence_number > covered
            and message.role in _SUMMARISABLE_ROLES
            and message.content
        ]
        if len(uncovered) <= self._settings.summary_keep_recent_messages:
            return None

        # The newest turns are never compressed. They hold the pronouns,
        # references and half-finished threads that a summary cannot carry, and
        # the model needs them exactly as written.
        eligible = uncovered[: -self._settings.summary_keep_recent_messages]
        if not eligible:
            return None

        pending_tokens = sum(_tokens_of(message) for message in uncovered)
        if pending_tokens < self._settings.summary_trigger_tokens:
            return None

        # Cap one checkpoint's transcript so a long backlog is worked through
        # over several turns rather than in one huge request.
        chosen: list = []
        running = 0
        for message in eligible:
            cost = _tokens_of(message)
            if chosen and running + cost > MAX_TRANSCRIPT_TOKENS:
                break
            chosen.append(message)
            running += cost

        end = _safe_boundary(messages, chosen[-1].sequence_number)
        if end <= covered:
            return None

        return SummaryRange(
            start=covered + 1,
            end=end,
            message_count=len(chosen),
            estimated_tokens=running,
        )

    async def looks_due(self, conversation_id: uuid.UUID) -> bool:
        """A cheap necessary-condition check, for deciding what to tell the UI.

        Two count queries rather than loading every message body. It can say
        "maybe" when `plan` would say no — the token threshold is the real
        test — and that is the right way round: the only consequence of a
        false positive is a status label the user sees for a moment on a turn
        that then runs at normal speed.
        """
        if self._summariser is None:
            return False
        async with session_scope(self._factory) as session:
            summary = await ConversationSummaryRepository(session).get(conversation_id)
            covered = summary.covered_through_sequence if summary else 0
            latest = await max_sequence(session, conversation_id)
        return (latest - covered) > self._settings.summary_keep_recent_messages

    # -- doing --------------------------------------------------------------

    async def maintain(self, conversation_id: uuid.UUID) -> MaintenanceOutcome:
        """Update the summary if it is due. Never raises.

        A failure here degrades context quality. Letting it propagate would
        turn "the summary is a little out of date" into "the user's message
        did not get answered", which is a far worse trade.
        """
        if self._summariser is None:
            return MaintenanceOutcome(reason="summarisation disabled")

        try:
            return await self._maintain(conversation_id)
        except BhishmaError as exc:
            self.diagnostics.maintenance_failures += 1
            logger.warning(
                "Summary maintenance failed for conversation %s: %s",
                conversation_id,
                type(exc).__name__,
            )
            return MaintenanceOutcome(
                attempted=True, requests=1, reason="summary provider unavailable"
            )
        except Exception:  # noqa: BLE001 - a chat turn must survive this
            self.diagnostics.maintenance_failures += 1
            logger.exception("Unexpected error during summary maintenance")
            return MaintenanceOutcome(attempted=True, reason="summary maintenance error")

    async def _maintain(self, conversation_id: uuid.UUID) -> MaintenanceOutcome:
        assert self._summariser is not None

        async with session_scope(self._factory) as session:
            previous = await ConversationSummaryRepository(session).get(conversation_id)
            messages = await MessageRepository(session).list_items(conversation_id)

        covered = previous.covered_through_sequence if previous else 0
        plan = self._plan_from(messages, covered)
        if plan is None:
            return MaintenanceOutcome(reason="not due")

        transcript = build_transcript(messages, plan.start, plan.end)
        if not transcript.strip():
            return MaintenanceOutcome(reason="nothing summarisable in range")

        self.diagnostics.maintenance_requests += 1
        try:
            data = await self._summariser.summarise(
                SummaryRequest(
                    previous=previous.data if previous else None,
                    transcript=transcript,
                    covered_from=plan.start,
                    covered_through=plan.end,
                )
            )
        except InvalidSummaryError as exc:
            # The previous summary is left exactly as it was, and the coverage
            # marker with it, so the same range is retried next time. A bad
            # summary is strictly worse than a slightly stale one.
            self.diagnostics.invalid_outputs += 1
            self.diagnostics.maintenance_failures += 1
            logger.warning(
                "Rejected summary for conversation %s (%s); keeping the previous one",
                conversation_id,
                exc.detail or "invalid",
            )
            return MaintenanceOutcome(
                attempted=True, requests=1, reason="summary output was invalid"
            )

        data = _bounded(data, self._settings.summary_max_tokens)

        # Coverage marker and summary land in one transaction. Marking messages
        # as covered without the summary that covers them would erase them from
        # every future context.
        async with session_scope(self._factory) as session:
            stored = await ConversationSummaryRepository(session).upsert(
                conversation_id,
                data,
                covered_through_sequence=plan.end,
                source_message_count=(previous.source_message_count if previous else 0)
                + plan.message_count,
            )
            facts = await ConversationFactRepository(session).record(
                conversation_id,
                _facts_from(data, plan.end),
                limit=self._settings.max_conversation_facts,
            )

        self.diagnostics.maintenance_successes += 1
        self.diagnostics.messages_summarised += plan.message_count
        self.diagnostics.facts_recorded += facts
        self.diagnostics.checkpoints.append(
            f"{conversation_id}:{plan.start}-{plan.end}"
        )
        logger.info(
            "Summarised conversation %s messages %d-%d (revision %d, %d fact(s) added)",
            conversation_id,
            plan.start,
            plan.end,
            stored.revision,
            facts,
        )
        return MaintenanceOutcome(
            attempted=True,
            succeeded=True,
            requests=1,
            covered_through=plan.end,
            messages_covered=plan.message_count,
            facts_recorded=facts,
            reason="summary updated",
        )

    # -- maintenance commands ----------------------------------------------

    async def rebuild(self, conversation_id: uuid.UUID) -> MaintenanceOutcome:
        """Throw the summary away and build it again from the raw messages.

        For after a prompt or schema change, when the stored summary is a
        product of rules that no longer apply. The raw conversation is intact,
        so this is always safe: nothing is being recovered, only recomputed.
        """
        async with session_scope(self._factory) as session:
            await ConversationSummaryRepository(session).delete(conversation_id)
            await ConversationFactRepository(session).delete_all(conversation_id)

        outcome = MaintenanceOutcome(reason="nothing to summarise")
        # Catches up in checkpoint-sized steps rather than one giant request.
        for _ in range(20):
            step = await self.maintain(conversation_id)
            if not step.attempted:
                break
            outcome = step
            if step.failed:
                break
        return outcome

    async def invalidate_from(self, conversation_id: uuid.UUID, sequence: int) -> bool:
        """Un-cover everything from `sequence` on, so it is summarised again."""
        async with session_scope(self._factory) as session:
            return await ConversationSummaryRepository(session).invalidate_from(
                conversation_id, sequence
            )

    async def status(self, conversation_id: uuid.UUID) -> str:
        """A readable state line for the CLI. Counts only."""
        async with session_scope(self._factory) as session:
            summary = await ConversationSummaryRepository(session).get(conversation_id)
            total = await max_sequence(session, conversation_id)
            facts = await ConversationFactRepository(session).count(conversation_id)

        if summary is None:
            return f"No summary yet ({total} message(s) stored, {facts} fact(s))."
        return (
            f"Summary revision {summary.revision}, covering messages "
            f"1-{summary.covered_through_sequence} of {total}. "
            f"{facts} conversation fact(s)."
        )


# --- transcript -----------------------------------------------------------


def build_transcript(messages, start: int, end: int) -> str:
    """Render a message range for the summariser.

    Speaker-prefixed plain text rather than JSON: the summariser is reading
    dialogue, and JSON structure in its input mostly invites it to echo JSON
    structure it was not asked for.
    """
    lines: list[str] = []
    for message in messages:
        if not (start <= message.sequence_number <= end):
            continue
        if message.role not in _SUMMARISABLE_ROLES or not message.content:
            continue
        text = message.content.strip()
        if not text:
            continue
        lines.append(f"[{message.sequence_number}] {message.role}: {text}")
    return "\n".join(lines)


def _safe_boundary(messages, proposed: int) -> int:
    """Move the coverage boundary so it never splits a tool exchange.

    A `function_call` whose `function_call_output` sits on the other side of
    the line produces history the provider rejects as malformed. Rather than
    repairing that afterwards, the boundary is placed where it cannot happen:
    at the last sequence number with no tool call left open.
    """
    open_calls: set[str] = set()
    safe = 0
    for message in messages:
        if message.sequence_number > proposed:
            break
        item = message.raw_item if isinstance(message.raw_item, dict) else {}
        item_type = item.get("type")
        call_id = item.get("call_id")
        if item_type == "function_call" and call_id:
            open_calls.add(call_id)
        elif item_type == "function_call_output" and call_id:
            open_calls.discard(call_id)
        if not open_calls:
            safe = message.sequence_number
    return safe


def _tokens_of(message) -> int:
    item = message.raw_item if isinstance(message.raw_item, dict) else {}
    if item:
        return estimate_tokens(item)
    return estimate_tokens({"content": message.content or ""})


# --- bounding -------------------------------------------------------------


def _bounded(data: ConversationSummaryData, max_tokens: int) -> ConversationSummaryData:
    """Trim a summary that came back larger than its budget.

    The prompt asks the summariser to compress rather than accumulate, and
    mostly it does. This is the part that does not depend on it complying:
    without a hard trim, a model that appends a little at every checkpoint
    reproduces the transcript eventually, and the whole mechanism has achieved
    nothing.

    Trimming order is by usefulness for continuing the work. Overview prose
    goes first; decisions and constraints are the last thing to lose, because
    they are the part a recent-message window could never have supplied.
    """
    if estimate_summary_tokens(data) <= max_tokens:
        return data

    trimmed = data.model_copy(deep=True)

    for _ in range(60):
        if estimate_summary_tokens(trimmed) <= max_tokens:
            return trimmed
        if len(trimmed.overview) > 400:
            trimmed.overview = trimmed.overview[:400].rsplit(" ", 1)[0] + "…"
        elif trimmed.unresolved_items:
            trimmed.unresolved_items.pop()
        elif len(trimmed.important_facts) > 4:
            trimmed.important_facts.pop()
        elif trimmed.overview:
            trimmed.overview = ""
        elif len(trimmed.constraints) > 3:
            trimmed.constraints.pop()
        elif len(trimmed.decisions) > 3:
            # Rejected decisions are the first to go: knowing what was chosen
            # matters more than knowing what was not.
            rejected = trimmed.rejected_decisions()
            if rejected:
                trimmed.decisions.remove(rejected[0])
            else:
                trimmed.decisions.pop()
        else:
            break

    logger.info("Summary trimmed to fit its %d-token budget", max_tokens)
    return trimmed


def estimate_summary_tokens(data: ConversationSummaryData) -> int:
    """Approximate cost of the rendered summary block."""
    from app.conversation.rendering import render_summary

    return estimate_tokens({"content": render_summary(data)})


def _facts_from(data: ConversationSummaryData, sequence: int) -> list[NewFact]:
    """Turn a checkpoint's structured output into conversation-local facts.

    This is the whole of fact extraction, and it deliberately costs nothing:
    the summariser has already been asked for `important_facts` and
    `constraints`, so pulling them out here is free. A second model call per
    turn to extract facts separately would double the cost of every long
    conversation to re-derive what the first call already produced.

    Nothing here reaches long-term memory. "The failing endpoint is
    /api/v1/chat" is true of this debugging session, not of the user.
    """
    facts: list[NewFact] = []
    for entry in data.important_facts:
        facts.append(
            NewFact(
                content=entry,
                kind="identifier" if has_identifier(entry) else "technical",
                importance=0.7 if has_identifier(entry) else 0.5,
                first_seen_sequence=sequence,
            )
        )
    for entry in data.constraints:
        # Constraints are pinned: a rule like "production target is Windows"
        # changes how any answer should be written, so it cannot be left to
        # whether it happens to match the current question lexically.
        facts.append(
            NewFact(
                content=entry,
                kind="constraint",
                importance=0.8,
                pinned=True,
                first_seen_sequence=sequence,
            )
        )
    return facts


