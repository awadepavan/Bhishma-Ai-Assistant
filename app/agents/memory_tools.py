"""Memory tools exposed to the Bhishma agent.

Four rules shape every tool here:

* **Constrained arguments.** `category` is an enum the SDK inlines into the
  JSON schema, and every string and limit is bounded. The model is an
  untrusted source of arguments.
* **Ownership comes from context, never parameters.** There is no `user_id`
  argument, so the model cannot address another user's memories.
* **Budgeted and cached.** Each turn allows a fixed number of tool calls, and
  equivalent searches within a turn are served from a cache.
* **Thin.** Validate, delegate to a service, return a compact structured
  result. No SQL and no business rules live here.
"""

from __future__ import annotations

import logging
import time
import uuid

from agents import RunContextWrapper, function_tool

from app.agents.context import BhishmaContext
from app.diagnostics.turn import ToolInvocation
from app.exceptions import BhishmaError
from app.memory.schemas import (
    DEFAULT_TOOL_LIMIT,
    MAX_CONTENT_LENGTH,
    MAX_QUERY_LENGTH,
    MAX_TOOL_LIMIT,
    MIN_TOOL_LIMIT,
    MemoryAction,
    MemoryActionResult,
    MemoryCandidate,
    MemoryCategory,
    MemorySource,
)

logger = logging.getLogger(__name__)

BUDGET_EXHAUSTED_MESSAGE = (
    "Tool budget for this turn is used up. Answer with what you already have."
)
MEMORY_UNAVAILABLE_MESSAGE = "I couldn't access your saved memory right now."


def _clamp_limit(limit: int) -> int:
    return max(MIN_TOOL_LIMIT, min(int(limit or DEFAULT_TOOL_LIMIT), MAX_TOOL_LIMIT))


def _clean_query(query: str) -> str:
    return (query or "").strip()[:MAX_QUERY_LENGTH]


def _parse_memory_id(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value).strip())
    except (ValueError, AttributeError, TypeError):
        return None


def memory_tools_enabled(wrapper: RunContextWrapper[BhishmaContext], agent) -> bool:
    """Show the memory tools only on turns that routing says involve memory.

    "Explain binary search" is answered with no memory tool schemas in the
    request: they cost tokens, and a tool the model cannot see is a tool it
    cannot call on a question that has nothing to do with the user. With no
    routing decision at all, the tools behave exactly as they always did.
    """
    decision = getattr(getattr(wrapper, "context", None), "capabilities", None)
    return decision is None or decision.use_memory


def memory_writes_enabled(wrapper: RunContextWrapper[BhishmaContext], agent) -> bool:
    """Show the writing tools only to the owner.

    Bhishma has two audiences: its owner, and other people asking about him.
    Reading is for both. Writing is not — a visitor typing "remember that he
    quit his job" must not be able to change what Bhishma believes. The tools
    are hidden rather than refused, so there is nothing for a visitor to argue
    the model into calling.
    """
    if not memory_tools_enabled(wrapper, agent):
        return False
    return bool(getattr(getattr(wrapper, "context", None), "is_owner", True))


class _Call:
    """Budget check, timing and redacted diagnostics for one tool call.

    Used as an async context manager so every tool records the same shape of
    telemetry without repeating the bookkeeping.
    """

    def __init__(self, context: BhishmaContext, name: str, summary: str) -> None:
        self.context = context
        self.invocation = ToolInvocation(name=name, arguments_summary=summary)
        self._started = 0.0

    def __enter__(self) -> _Call:
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.invocation.duration_ms = round((time.perf_counter() - self._started) * 1000, 2)
        if exc is not None:
            self.invocation.success = False
            self.invocation.error = type(exc).__name__
        self.context.diagnostics.record(self.invocation)
        return False


@function_tool(is_enabled=memory_writes_enabled)
async def remember_information(
    wrapper: RunContextWrapper[BhishmaContext],
    content: str,
    category: MemoryCategory,
    importance: float = 0.6,
) -> str:
    """Store one durable fact about the user in long-term memory.

    Use when the user asks you to remember something, or states clearly durable
    personal information: their job, an ongoing project, a stable preference, a
    skill, or a goal.

    Do not use for small talk, passing remarks, temporary values, or anything
    you inferred or suggested yourself rather than being told.

    Store one atomic fact per call. For "I'm learning Python and FastAPI", call
    this twice rather than storing one combined sentence.

    Args:
        content: One short standalone sentence about the user, for example
            "User prefers practical examples when learning".
        category: Which kind of fact this is.
        importance: How much this matters for future conversations, 0.0-1.0.
    """
    context = wrapper.context

    if context.memory_action_handled:
        # The deterministic layer already stored this exact instruction.
        return "Already saved before this reply; do not store it again."

    with _Call(context, "remember_information", f"category={category.value}") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        text = (content or "").strip()
        if len(text) > MAX_CONTENT_LENGTH:
            call.invocation.success = False
            return (
                f"That is too long to store as a single memory "
                f"({len(text)} characters, limit {MAX_CONTENT_LENGTH}). "
                "Store one short atomic fact instead."
            )

        try:
            decision = await context.memories.remember(
                MemoryCandidate(
                    content=text,
                    category=category,
                    source=MemorySource.explicit_user,
                    importance=max(0.0, min(importance, 1.0)),
                    source_conversation_id=context.conversation_id,
                    source_message_id=context.current_message_id,
                ),
                grounding_message=context.user_message or None,
            )
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        if decision.memory_id is not None:
            context.memories_written.append(decision.memory_id)
            call.invocation.result_count = 1

        result = MemoryActionResult(
            success=decision.action is not MemoryAction.ignore,
            action="remember",
            memory_id=decision.memory_id,
            message={
                MemoryAction.add: "Stored.",
                MemoryAction.update: "Stored, replacing the outdated version.",
                MemoryAction.duplicate: "Already known; nothing new stored.",
                MemoryAction.ignore: "Not stored (not durable personal information).",
            }[decision.action],
        )
        return result.render()


@function_tool(is_enabled=memory_tools_enabled)
async def search_memory(
    wrapper: RunContextWrapper[BhishmaContext],
    query: str,
    category: MemoryCategory | None = None,
    limit: int = DEFAULT_TOOL_LIMIT,
) -> str:
    """Look up what you know about the user.

    Use before answering a question that depends on personal information from
    earlier conversations, such as "what am I learning?", "what projects am I
    working on?" or "what do you know about me?".

    Do not use for general knowledge questions that do not depend on who the
    user is. Search once per topic; results are remembered within this reply.

    Args:
        query: What to look for, in plain words.
        category: Optionally narrow to one kind of fact.
        limit: Maximum matches to return (1-10).
    """
    context = wrapper.context
    text = _clean_query(query)
    bounded = _clamp_limit(limit)
    key = context.cache_key(text, category, bounded)

    cached = context.cached_search(key)
    if cached is not None:
        # Served without a database hit and without spending budget.
        return cached  # type: ignore[return-value]

    with _Call(context, "search_memory", f"limit={bounded}") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        try:
            matches = await context.memories.search_structured(
                text, limit=bounded, category=category, record_access=True
            )
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        call.invocation.result_count = len(matches.matches)
        context.memories_touched.extend(match.memory_id for match in matches.matches)

        rendered = matches.render()
        context.store_search(key, rendered)
        return rendered


@function_tool(is_enabled=memory_tools_enabled)
async def list_memories(
    wrapper: RunContextWrapper[BhishmaContext],
    category: MemoryCategory | None = None,
    limit: int = MAX_TOOL_LIMIT,
) -> str:
    """List what is stored about the user, most important first.

    Use for broad questions like "what do you know about me?" where no specific
    search term applies.

    Args:
        category: Optionally restrict to one kind of fact.
        limit: Maximum memories to list (1-10).
    """
    context = wrapper.context
    bounded = _clamp_limit(limit)

    with _Call(context, "list_memories", f"limit={bounded}") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        try:
            memories = await context.memories.list(category=category, limit=bounded)
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        call.invocation.result_count = len(memories)
        if not memories:
            return "Nothing is stored about the user yet."

        lines = [f"- ({m.id}) [{m.category.value}] {m.content}" for m in memories]
        return "<user_memory>\n" + "\n".join(lines) + "\n</user_memory>"


@function_tool(is_enabled=memory_writes_enabled)
async def update_memory(
    wrapper: RunContextWrapper[BhishmaContext],
    memory_id: str,
    content: str,
    category: MemoryCategory | None = None,
) -> str:
    """Correct a stored memory that is wrong or out of date.

    Find the memory with search_memory first to get its id. Use this when the
    user corrects you, instead of storing a second contradictory fact.

    Args:
        memory_id: Id of the memory to change, taken from a search result.
        content: The corrected fact.
        category: Optionally move it to a different category.
    """
    context = wrapper.context

    with _Call(context, "update_memory", "by_id") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        parsed = _parse_memory_id(memory_id)
        if parsed is None:
            call.invocation.success = False
            return "That memory id is not valid. Use search_memory to find the right one."

        text = (content or "").strip()
        if len(text) > MAX_CONTENT_LENGTH:
            call.invocation.success = False
            return f"That is too long; keep a memory under {MAX_CONTENT_LENGTH} characters."

        try:
            # `correct`, not `update`: a user correction supersedes the old
            # fact and keeps it as history, rather than overwriting it.
            updated = await context.memories.correct(parsed, content=text, category=category)
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        if updated is None:
            call.invocation.success = False
            return "No memory with that id exists."

        call.invocation.result_count = 1
        context.memories_written.append(updated.id)
        return "Updated."


@function_tool(is_enabled=memory_writes_enabled)
async def forget_memory(
    wrapper: RunContextWrapper[BhishmaContext],
    description: str,
) -> str:
    """Forget something previously remembered about the user.

    Describe the fact in plain words. If exactly one stored memory clearly
    matches, it is forgotten. If several could match, nothing is changed and
    you are given the options — ask the user which one they mean, then call
    this again with their answer.

    Args:
        description: The fact to forget, for example "that I prefer Java".
    """
    context = wrapper.context

    if context.memory_action_handled:
        return "Already handled before this reply; do not repeat it."

    with _Call(context, "forget_memory", "by_description") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        try:
            result = await context.memories.forget_by_description(_clean_query(description))
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        call.invocation.result_count = len(result.options) if result.needs_clarification else 1
        return result.render()


@function_tool(is_enabled=memory_tools_enabled)
async def get_user_profile(wrapper: RunContextWrapper[BhishmaContext]) -> str:
    """Read the user's structured profile: name, occupation and location.

    Use when the answer depends on who the user is. Fields that were never
    provided are absent; never guess at them.
    """
    context = wrapper.context

    with _Call(context, "get_user_profile", "-") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        try:
            profile = await context.profile.get()
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        known = {key: value for key, value in profile.items() if value}
        call.invocation.result_count = len(known)
        if not known:
            return "The user profile is empty."
        body = "\n".join(f"- {key.replace('_', ' ')}: {value}" for key, value in known.items())
        return "<user_memory>\n" + body + "\n</user_memory>"


@function_tool(is_enabled=memory_writes_enabled)
async def update_user_profile(
    wrapper: RunContextWrapper[BhishmaContext],
    display_name: str | None = None,
    occupation: str | None = None,
    location: str | None = None,
) -> str:
    """Record a structured identity fact the user stated about themselves.

    Only these three stable fields. Anything else belongs in
    remember_information. Only pass a field the user actually stated; never
    infer one.

    Args:
        display_name: What the user is called.
        occupation: The user's current job or role.
        location: Where the user is based.
    """
    context = wrapper.context

    with _Call(context, "update_user_profile", "-") as call:
        if not context.consume_budget():
            call.invocation.success = False
            return BUDGET_EXHAUSTED_MESSAGE

        fields = {
            key: value.strip()[:160]
            for key, value in (
                ("display_name", display_name),
                ("occupation", occupation),
                ("location", location),
            )
            if value and value.strip()
        }
        if not fields:
            return "Nothing to update."

        try:
            await context.profile.update(**fields)
        except BhishmaError:
            call.invocation.success = False
            return MEMORY_UNAVAILABLE_MESSAGE

        call.invocation.result_count = len(fields)
        return "Profile updated."


MEMORY_TOOLS = [
    remember_information,
    search_memory,
    list_memories,
    update_memory,
    forget_memory,
    get_user_profile,
    update_user_profile,
]
