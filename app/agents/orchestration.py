"""Turn preparation: what happens before the model is called.

    user message
      -> deterministic command layer   (may complete the memory op outright)
      -> memory retrieval              (database query, no provider call)
      -> knowledge retrieval           (database query + one query embedding)
      -> runtime context               (identity, budget, diagnostics)
      -> agent

The deterministic layer exists because "Remember that I prefer Python" is not
a judgement call. Executing it in Python makes it reliable, idempotent and
free, and leaves the model to do the part it is actually good at: replying.
"""

from __future__ import annotations

import logging

from app.agents.context import DEFAULT_EXTERNAL_TOOL_BUDGET, BhishmaContext
from app.capabilities.models import CapabilityDecision
from app.capabilities.router import CapabilityRouter
from app.capabilities.scope import ScopeDecision, ScopeGuard
from app.diagnostics.turn import TurnDiagnostics
from app.exceptions import BhishmaError
from app.knowledge.turn import KnowledgeTurnResult, KnowledgeTurnRetriever
from app.memory.commands import (
    CommandKind,
    ParsedCommand,
    is_storable,
    parse_command,
    to_statement,
)
from app.memory.schemas import MemoryAction, MemoryCandidate, MemoryCategory, MemorySource
from app.memory.service import MemoryService, ProfileService

logger = logging.getLogger(__name__)


async def apply_explicit_command(
    command: ParsedCommand,
    memories: MemoryService,
    context: BhishmaContext,
) -> bool:
    """Carry out a recognised memory command. Returns True if fully handled.

    Returning False means the agent should handle it after all — used when the
    command is recognised but cannot be completed safely, such as an ambiguous
    "forget".
    """
    if command.kind is CommandKind.forget:
        result = await memories.forget_by_description(command.body)
        if result.needs_clarification:
            # Ambiguous: leave it to the agent so it can ask the user, and do
            # not mark the turn as handled.
            logger.info("Explicit forget was ambiguous; deferring to the agent")
            return False
        context.diagnostics.deterministic_command = "forget"
        return True

    if not is_storable(command.body):
        logger.info("Explicit remember rejected: content not storable")
        return False

    statement = to_statement(command.body)
    category = command.category or MemoryCategory.personal

    decision = await memories.remember(
        MemoryCandidate(
            content=statement,
            category=category,
            # The user said "remember this", so it is explicit by definition.
            source=MemorySource.explicit_user,
            source_conversation_id=context.conversation_id,
            source_message_id=context.current_message_id,
        )
    )

    if decision.action is MemoryAction.ignore:
        return False

    if decision.memory_id is not None:
        context.memories_written.append(decision.memory_id)
    context.diagnostics.deterministic_command = command.kind.value
    logger.info(
        "Deterministic %s handled (action=%s, category=%s)",
        command.kind.value,
        decision.action.value,
        category.value,
    )
    return True


async def prepare_context(
    *,
    message: str,
    memories: MemoryService,
    profile: ProfileService,
    conversation_id,
    user_id,
    retrieval_limit: int,
    tool_budget: int,
    knowledge: KnowledgeTurnRetriever | None = None,
    diagnostics: TurnDiagnostics | None = None,
    router: CapabilityRouter | None = None,
    toolbox=None,
    external_tool_budget: int = DEFAULT_EXTERNAL_TOOL_BUDGET,
    guard: ScopeGuard | None = None,
    conversation_words: frozenset[str] = frozenset(),
    has_history: bool = False,
    is_owner: bool = True,
) -> BhishmaContext:
    """Build the runtime context for one turn.

    Never raises for memory problems: if the database is unavailable, the turn
    proceeds without personal context rather than failing outright. A degraded
    answer beats no answer.
    """
    diagnostics = diagnostics or TurnDiagnostics()
    context = BhishmaContext(
        memories=memories,
        profile=profile,
        user_id=user_id,
        conversation_id=conversation_id,
        user_message=message,
        tool_budget=tool_budget,
        diagnostics=diagnostics,
        toolbox=toolbox,
        external_tool_budget=external_tool_budget,
        is_owner=is_owner,
    )

    command = parse_command(message)
    if command is not None and not is_owner:
        # Only the owner may change what Bhishma believes about them. A
        # visitor's "remember that he..." is read as an ordinary question,
        # not as an instruction to the store.
        logger.info("Memory command ignored: the request is not from the owner")
        command = None

    # Scope first, and before anything that costs: a request with nothing to
    # do with the user is refused without a query, an embedding or a tool.
    context.scope = await _scope(
        guard,
        message,
        command=command,
        conversation_words=conversation_words,
        has_history=has_history,
    )
    _record_scope(diagnostics, context.scope)
    if context.scope is not None and context.scope.blocked:
        return context

    if command is not None:
        try:
            context.memory_action_handled = await apply_explicit_command(
                command, memories, context
            )
        except BhishmaError:
            logger.warning("Deterministic memory command failed; deferring to the agent")
            context.memory_action_handled = False

    # Decide what this turn needs before retrieving anything. Routing is local
    # and free; everything below it may cost a query embedding, so a general
    # question should never reach it.
    decision = await _route(router, message, command)
    context.capabilities = decision
    _record_decision(diagnostics, decision, toolbox)

    if decision is None or decision.use_memory:
        try:
            retrieved = await memories.build_context(message, limit=retrieval_limit)
            context.memory_block = retrieved.block
            context.memories_touched.extend(retrieved.ids)
            diagnostics.preloaded_memories = len(retrieved.memories)
            _record_retrieval(diagnostics, memories)
            context.profile_summary = await profile.summary_line()
        except BhishmaError:
            logger.warning("Memory unavailable for this turn; continuing without context")
    else:
        diagnostics.memory_skipped_reason = "not_required"

    # Knowledge last, and after the command layer, so a turn that was already
    # settled deterministically ("remember that I prefer Python") does not
    # spend an embedding request searching documents for it.
    #
    # This is the one search per turn. What it ranks is handed to the context
    # builder, which decides how much of it fits; nothing downstream searches
    # again, and no route handler knows retrieval happened.
    if knowledge is not None:
        if decision is None or decision.use_rag:
            outcome = await knowledge.retrieve(
                message, command_handled=context.memory_action_handled
            )
        else:
            outcome = knowledge.skipped(
                message, command_handled=context.memory_action_handled
            )
        context.knowledge_results = outcome.results
        _record_knowledge(diagnostics, outcome)

    return context


async def _scope(
    guard: ScopeGuard | None,
    message: str,
    *,
    command: ParsedCommand | None,
    conversation_words: frozenset[str],
    has_history: bool,
) -> ScopeDecision | None:
    """The turn's scope decision, or None when no guard is configured."""
    if guard is None:
        return None
    return await guard.evaluate(
        message,
        command=command,
        conversation_words=conversation_words,
        has_history=has_history,
    )


def _record_scope(diagnostics: TurnDiagnostics, decision: ScopeDecision | None) -> None:
    if decision is None:
        return
    diagnostics.scope = decision.scope.value
    diagnostics.scope_reason = decision.reason
    diagnostics.scope_blocked = decision.blocked


async def _route(
    router: CapabilityRouter | None, message: str, command: ParsedCommand | None
) -> CapabilityDecision | None:
    """The turn's capability decision, or None to retrieve as before routing.

    A routing failure degrades to the previous behaviour — everything
    retrieved, every tool offered — rather than to a turn with no context.
    Over-retrieving costs a request; under-retrieving costs a wrong answer.
    """
    if router is None:
        return None
    try:
        return await router.route(message, command=command)
    except Exception:  # noqa: BLE001 - routing must never fail a turn
        logger.warning("Capability routing failed; using full context for this turn")
        return None


def _record_decision(
    diagnostics: TurnDiagnostics, decision: CapabilityDecision | None, toolbox
) -> None:
    """Capability names and reason codes. Never the words behind them."""
    if decision is None:
        return
    diagnostics.routing_applied = True
    diagnostics.capabilities = [capability.value for capability in decision.capabilities]
    diagnostics.routing_reasons = list(decision.reasons)
    diagnostics.tool_groups_offered = sorted(group.value for group in decision.tool_groups)
    diagnostics.tools_unavailable = sorted(group.value for group in decision.unavailable_tools)


def _record_knowledge(diagnostics: TurnDiagnostics, outcome: KnowledgeTurnResult) -> None:
    """Copy the retrieval account onto the turn.

    Counts, a mode name, and a fallback reason. Injection counts are filled in
    later by the context builder, which is the thing that knows how many
    passages actually fitted the budget.
    """
    diagnostics.knowledge_search_performed = outcome.performed
    diagnostics.knowledge_mode = outcome.mode
    diagnostics.knowledge_candidates = outcome.candidates
    diagnostics.knowledge_results = outcome.found
    diagnostics.knowledge_semantic_available = outcome.semantic_available
    diagnostics.knowledge_query_embedding_requests = outcome.query_embedding_requests
    diagnostics.knowledge_fallback_reason = outcome.fallback_reason
    diagnostics.knowledge_skipped_reason = outcome.skipped_reason


def _record_retrieval(diagnostics: TurnDiagnostics, memories) -> None:
    """Copy retrieval and embedding counters onto the turn.

    Counts and a mode name only. Never a vector, never a similarity score, and
    never the memory text — a debug view exists to explain a decision, not to
    reproduce the data behind it.
    """
    stats = getattr(memories, "last_retrieval_stats", None)
    if stats is not None:
        diagnostics.retrieval_mode = stats.mode
        diagnostics.semantic_candidates = stats.semantic_candidates
        diagnostics.lexical_candidates = stats.lexical_candidates
        diagnostics.merged_candidates = stats.merged_candidates
        diagnostics.retrieval_fell_back = stats.fell_back

    embeddings = getattr(memories, "embeddings", None)
    if embeddings is not None:
        counters = embeddings.diagnostics
        diagnostics.query_embedding_calls = counters.query_embedding_calls
        diagnostics.embedding_cache_hits = counters.embedding_cache_hits
        diagnostics.embedding_failures = counters.embedding_failures
