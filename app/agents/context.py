"""Per-run context handed to Bhishma's tools.

This object is **application state, never prompt text**. The SDK passes it to
tools through `RunContextWrapper`; it is not serialised into the model's
input. The only user data the model ever sees is the memory block the chat
service prepares explicitly.

It also carries the security-relevant identifiers. `user_id` and
`conversation_id` live here rather than being tool parameters, so the model
cannot ask to read or modify another user's memories: it has no way to name
one.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.capabilities.models import CapabilityDecision
from app.capabilities.scope import ScopeDecision
from app.database.models import DEFAULT_USER_ID
from app.diagnostics.turn import TurnDiagnostics
from app.memory.normalization import normalize
from app.memory.service import MemoryService, ProfileService

if TYPE_CHECKING:
    from app.tools.registry import ToolServices

# How many memory tool calls one turn may make. Enough for a message carrying
# three distinct facts, low enough to stop a search/search/search loop.
DEFAULT_TOOL_BUDGET = 3

# Calculator, clock, weather and web search calls per turn, counted apart from
# memory so a lookup can never use up the budget a memory write needs.
DEFAULT_EXTERNAL_TOOL_BUDGET = 3


@dataclass
class BhishmaContext:
    memories: MemoryService
    profile: ProfileService

    # --- identity, injected by the application, never by the model ---------
    user_id: uuid.UUID = DEFAULT_USER_ID
    conversation_id: uuid.UUID | None = None
    current_message_id: uuid.UUID | None = None

    # The message being answered. Used to check that anything the agent tries
    # to remember is grounded in what the user actually said.
    user_message: str = ""

    # Prepared context for the prompt. Retrieval is a database query, so this
    # costs no extra provider request.
    memory_block: str = ""
    profile_summary: str = ""

    # The conversation's own summary and facts, rendered. Conversation-local
    # and kept apart from `memory_block` all the way to the prompt: one
    # describes this chat, the other describes the user, and a reader of the
    # assembled prompt should never have to guess which is which.
    conversation_block: str = ""

    # Passages from the user's own documents, rendered and fenced. A third
    # block for a third reason: a memory is something Bhishma inferred and may
    # be wrong, a knowledge passage is something the user wrote and can be
    # cited by path and line. Merging them would erase exactly the distinction
    # the answer needs in order to prefer one over the other.
    knowledge_block: str = ""
    # Source paths of the injected passages, in rank order. Carried so a reply
    # or a future citation UI can name a source without a second lookup —
    # never a chunk id, never a database key.
    knowledge_sources: list[str] = field(default_factory=list)
    # The full ranked results, kept for the turn. §33: a future
    # retrieval-only fallback has somewhere to read from without searching
    # again, and nothing today depends on it.
    knowledge_results: list = field(default_factory=list)

    # Set when the deterministic command layer already performed the memory
    # operation, so the agent does not repeat it.
    memory_action_handled: bool = False

    tool_budget: int = DEFAULT_TOOL_BUDGET
    diagnostics: TurnDiagnostics = field(default_factory=TurnDiagnostics)

    # Whether the person asking is the owner, as opposed to somebody else
    # asking about them. Reading is for everyone; writing is not. Defaults to
    # True so a local, single-user deployment behaves exactly as it always has.
    is_owner: bool = True

    # Whether the request was about the user at all. A blocked decision means
    # nothing below ran: no retrieval, no tools, no model request.
    scope: ScopeDecision | None = None
    # What routing decided this turn needs. None means no routing ran, and
    # every capability behaves as it did before routing existed.
    capabilities: CapabilityDecision | None = None
    # Providers for the non-memory tools. None means none are available.
    toolbox: ToolServices | None = None
    external_tool_budget: int = DEFAULT_EXTERNAL_TOOL_BUDGET

    memories_touched: list[uuid.UUID] = field(default_factory=list)
    memories_written: list[uuid.UUID] = field(default_factory=list)

    # Turn-scoped search cache: two phrasings of the same question inside one
    # turn should not hit the database twice.
    _search_cache: dict[tuple, object] = field(default_factory=dict, repr=False)

    # -- tool budget --------------------------------------------------------

    def consume_budget(self) -> bool:
        """Claim one tool call. False means the budget is spent."""
        if self.tool_budget <= 0:
            self.diagnostics.tool_calls_blocked += 1
            return False
        self.tool_budget -= 1
        return True

    def consume_external_budget(self) -> bool:
        """Claim one non-memory tool call. False means that budget is spent."""
        if self.external_tool_budget <= 0:
            self.diagnostics.tool_calls_blocked += 1
            return False
        self.external_tool_budget -= 1
        return True

    @property
    def budget_exhausted(self) -> bool:
        return self.tool_budget <= 0

    # -- search cache -------------------------------------------------------

    @staticmethod
    def cache_key(query: str, category, limit: int) -> tuple:
        """Equivalent queries share a key.

        Normalising means "current project" and "Current project." are one
        lookup, which is the common redundant-search case.
        """
        return (normalize(query), getattr(category, "value", category), limit)

    def cached_search(self, key: tuple):
        hit = self._search_cache.get(key)
        if hit is not None:
            self.diagnostics.search_cache_hits += 1
        return hit

    def store_search(self, key: tuple, value) -> None:
        self._search_cache[key] = value
