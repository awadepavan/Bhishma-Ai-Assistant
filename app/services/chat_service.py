"""Orchestrates one chat turn.

    user message
        -> resolve conversation
        -> DatabaseSession (history from our tables)
        -> Runner.run / run_streamed
        -> Gemini
        -> reply

The service never writes the user or assistant message itself: the SDK does
that through the session, which is precisely what keeps one source of truth.
Writing them here as well would duplicate every turn.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from agents import Agent, MaxTurnsExceeded, Runner
from openai.types.responses import ResponseTextDeltaEvent
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.bhishma import build_bhishma_agent
from app.agents.context import BhishmaContext
from app.agents.orchestration import prepare_context
from app.capabilities.router import CapabilityRouter
from app.capabilities.scope import SCOPE_RESPONSE, ScopeGuard, conversation_vocabulary
from app.capabilities.vocabulary import RoutingVocabularyProvider
from app.config import Settings, get_settings
from app.conversation.context_builder import ConversationContextBuilder
from app.conversation.maintenance import ConversationMaintenanceService
from app.conversation.summariser import Summariser, build_summariser
from app.database.database import session_scope
from app.database.models import DEFAULT_USER_ID
from app.database.repositories.messages import MessageRepository
from app.diagnostics.turn import TurnDiagnostics
from app.exceptions import AgentLoopError, BhishmaError, EmptyMessageError
from app.knowledge.retrieval import KnowledgeRetriever
from app.knowledge.turn import KnowledgeTurnRetriever
from app.memory.service import MemoryService, ProfileService
from app.providers.errors import translate_provider_error
from app.services.conversation_service import ConversationService
from app.sessions.database_session import DatabaseSession
from app.sessions.windowing import HistoryWindow, TokenBudgetWindow
from app.tools.registry import ToolServices

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 32_000


@dataclass(frozen=True, slots=True)
class MemoryActionSummary:
    """Safe, public description of what a turn did to memory.

    Intentionally coarse: an action name and whether it worked. No ids, no
    content, no tool arguments.
    """

    action: str
    success: bool


@dataclass(frozen=True, slots=True)
class ChatTurn:
    conversation_id: uuid.UUID
    reply: str
    title: str | None = None  # set when this turn named the conversation
    memories_used: list[uuid.UUID] = field(default_factory=list)
    memories_written: list[uuid.UUID] = field(default_factory=list)
    diagnostics: TurnDiagnostics | None = None
    memory_action: MemoryActionSummary | None = None
    message_id: uuid.UUID | None = None


class ChatService:
    def __init__(
        self,
        *,
        conversations: ConversationService | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        settings: Settings | None = None,
        agent: Agent | None = None,
        window: HistoryWindow | None = None,
        memories: MemoryService | None = None,
        profile: ProfileService | None = None,
        user_id: uuid.UUID = DEFAULT_USER_ID,
        embeddings=None,
        summariser: Summariser | None = None,
        context_builder: ConversationContextBuilder | None = None,
        knowledge: KnowledgeRetriever | None = None,
        router: CapabilityRouter | None = None,
        toolbox: ToolServices | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._user_id = user_id
        self._conversations = conversations or ConversationService(
            session_factory, user_id=user_id
        )
        self._factory = session_factory
        self._memories = memories or MemoryService(
            session_factory,
            user_id=user_id,
            embeddings=embeddings,
            retrieval_mode=self._settings.memory_retrieval_mode,
        )
        self._profile = profile or ProfileService(session_factory, user_id=user_id)
        # The database keeps everything; this bounds only what reaches the model.
        self._window = window or TokenBudgetWindow(
            max_tokens=self._settings.max_history_tokens,
            max_items=self._settings.max_history_messages,
        )
        # Conversation intelligence. Built here rather than injected from the
        # API layer so the CLI and the HTTP API get identical behaviour.
        self.maintenance = ConversationMaintenanceService(
            session_factory,
            summariser=summariser if summariser is not None else build_summariser(self._settings),
            settings=self._settings,
        )
        self._context = context_builder or ConversationContextBuilder(
            session_factory, maintenance=self.maintenance, settings=self._settings
        )
        # Knowledge retrieval. Built here for the same reason maintenance is:
        # the CLI and the HTTP API must behave identically, and a route
        # handler has no business knowing that retrieval exists.
        #
        # A misconfigured embedding provider is not fatal — building the
        # retriever can raise on a bad configuration, and a chat service that
        # refused to start over the knowledge base would be worse than one
        # that simply answers without it.
        self._knowledge = KnowledgeTurnRetriever(
            knowledge or self._build_retriever(),
            settings=self._settings,
        )
        # Providers for calculator, clock, weather and web search. Building
        # them makes no request; a provider is only contacted by a tool call.
        self.toolbox = toolbox if toolbox is not None else ToolServices.from_settings(
            self._settings
        )
        # One vocabulary reader shared by the scope guard and the router: both
        # ask the same local questions, and the knowledge half is cached.
        self._vocabulary = RoutingVocabularyProvider(
            self._factory, memories=self._memories, settings=self._settings
        )
        # Scope: is this request about the user at all? Runs before routing,
        # so an unrelated question costs no query, no embedding and no reply
        # from the model.
        self._scope = ScopeGuard(
            self._vocabulary, enabled=self._settings.scope_guard_enabled
        )
        # Capability routing: what each turn needs, decided before any
        # retrieval. Built here, like knowledge, so the CLI and the API route
        # identically.
        self._router = router if router is not None else self._build_router()

        self.last_diagnostics: TurnDiagnostics | None = None
        # Set after each turn so a streaming caller can report the memory side
        # effect once the stream has finished.
        self.last_memory_action: MemoryActionSummary | None = None
        # Built lazily so constructing the service never requires a valid API key.
        self._agent = agent

    def _build_retriever(self) -> KnowledgeRetriever | None:
        if not self._settings.knowledge_retrieval_enabled:
            return None
        try:
            return KnowledgeRetriever(self._factory, settings=self._settings)
        except Exception:  # noqa: BLE001 - knowledge is an enhancement
            logger.warning(
                "Knowledge retrieval unavailable; chat will answer without it"
            )
            return None

    def _build_router(self) -> CapabilityRouter | None:
        if not self._settings.capability_routing_enabled:
            return None
        return CapabilityRouter(
            self._vocabulary, available_tools=self.toolbox.available_groups
        )

    @property
    def router(self) -> CapabilityRouter | None:
        return self._router

    @property
    def knowledge_enabled(self) -> bool:
        return self._knowledge.enabled

    @property
    def agent(self) -> Agent:
        if self._agent is None:
            self._agent = build_bhishma_agent(settings=self._settings)
        return self._agent

    def session_for(
        self,
        conversation_id: uuid.UUID,
        *,
        window: HistoryWindow | None = None,
        after_sequence: int = 0,
    ) -> DatabaseSession:
        """The history session for one turn.

        The window is per-turn rather than per-service now: how much room raw
        history gets depends on what else this particular turn is carrying, so
        it cannot be decided once at construction.
        """
        return DatabaseSession(
            conversation_id,
            session_factory=self._factory,
            window=window or self._window,
            after_sequence=after_sequence,
        )

    @staticmethod
    def _validate(message: str) -> str:
        text = (message or "").strip()
        if not text:
            raise EmptyMessageError()
        if len(text) > MAX_MESSAGE_CHARS:
            raise BhishmaError(
                "That message is too long to send. Please split it into smaller parts."
            )
        return text

    async def _prepare(self, conversation_id: uuid.UUID | str, message: str):
        """Shared setup: validate, confirm the conversation, title it, and
        assemble everything this turn's context needs.

        The order matters. Memory retrieval and summary loading are local
        database work, so a conversation that does not exist, a message that
        cannot fit, or an explicit memory command all resolve before any
        provider quota is spent. The one provider request this method can make
        is summary maintenance, and only when a conversation has grown past the
        checkpoint threshold.
        """
        text = self._validate(message)
        conversation_id = self._conversations.parse_id(conversation_id)
        # Raises ConversationNotFoundError for a deleted/unknown conversation
        # before any provider quota is spent.
        await self._conversations.get(conversation_id)
        title = await self._conversations.ensure_title(conversation_id, text)

        # What this conversation has been about, for scope only. A follow-up
        # inherits the scope of what it follows: "What is BaseModel?" belongs
        # to the user's learning once they have said they are studying it.
        recent = await self._recent_texts(conversation_id)

        context = await prepare_context(
            message=text,
            memories=self._memories,
            profile=self._profile,
            conversation_id=conversation_id,
            user_id=self._user_id,
            retrieval_limit=self._settings.memory_retrieval_limit,
            tool_budget=self._settings.max_memory_tool_calls_per_turn,
            knowledge=self._knowledge,
            router=self._router,
            # With routing switched off, no external tools either: that switch
            # promises the behaviour from before routing, which had none.
            toolbox=self.toolbox if self._router is not None else None,
            external_tool_budget=self._settings.max_external_tool_calls_per_turn,
            guard=self._scope,
            conversation_words=conversation_vocabulary(recent),
            has_history=bool(recent),
        )

        if context.scope is not None and context.scope.blocked:
            # Stop before the context builder: assembling context can trigger
            # summary maintenance, which is a provider request, and this turn
            # is never going to the model.
            return conversation_id, text, title, context, None

        built = await self._context.build(
            conversation_id,
            text,
            memory_block=context.memory_block,
            profile_summary=context.profile_summary,
            knowledge=context.knowledge_results,
        )
        # The builder owns the budget, so what it returns is what the prompt
        # gets — including any trimming it had to do.
        context.memory_block = built.memory_block
        context.profile_summary = built.profile_summary
        context.conversation_block = built.conversation_block()
        context.knowledge_block = built.knowledge_block
        context.knowledge_sources = built.knowledge.sources
        _record_context(context.diagnostics, built)

        return conversation_id, text, title, context, built

    async def _recent_texts(self, conversation_id: uuid.UUID) -> list[str]:
        """The last few messages as plain text. Local, and never sent anywhere."""
        limit = self._settings.scope_history_messages
        if limit <= 0:
            return []
        try:
            async with session_scope(self._factory) as session:
                items = await MessageRepository(session).list_items(
                    conversation_id, limit=limit
                )
        except BhishmaError:
            return []
        return [_item_text(item) for item in items]

    async def _refuse(self, conversation_id: uuid.UUID, text: str) -> str:
        """Answer an out-of-scope turn without the model.

        The SDK normally writes both messages through the session. Nothing ran
        here, so the turn is written directly — otherwise the conversation
        would show a question with no answer.
        """
        await self.session_for(conversation_id).add_items(
            [
                {"role": "user", "content": text},
                {
                    "id": f"msg_{uuid.uuid4().hex[:12]}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": SCOPE_RESPONSE, "annotations": []}
                    ],
                },
            ]
        )
        return SCOPE_RESPONSE

    def _finish_refusal(
        self, conversation_id: uuid.UUID, context: BhishmaContext
    ) -> TurnDiagnostics:
        diagnostics = context.diagnostics
        logger.info(
            "Turn refused as out of scope conversation=%s %s",
            conversation_id,
            diagnostics.as_log_fields(),
        )
        self.last_diagnostics = diagnostics
        self.last_memory_action = None
        return diagnostics

    def _finish(
        self, conversation_id: uuid.UUID, context: BhishmaContext, session: DatabaseSession
    ) -> TurnDiagnostics:
        """Record what the turn actually did. Counts only, never content."""
        diagnostics = context.diagnostics
        # "20 of 184" should count everything stored, not only what this turn
        # chose to load: the whole claim of this phase is that the database
        # keeps all of it.
        diagnostics.history_items_total = max(
            session.last_items_stored, session.last_items_total
        )
        diagnostics.history_items_used = session.last_items_selected
        logger.info(
            "Turn complete conversation=%s %s", conversation_id, diagnostics.as_log_fields()
        )
        self.last_diagnostics = diagnostics
        self.last_memory_action = _summarise_memory_action(context)
        return diagnostics

    async def send(self, conversation_id: uuid.UUID | str, message: str) -> ChatTurn:
        """Run one non-streaming turn."""
        conversation_id, text, title, context, built = await self._prepare(
            conversation_id, message
        )
        if context.scope is not None and context.scope.blocked:
            reply = await self._refuse(conversation_id, text)
            diagnostics = self._finish_refusal(conversation_id, context)
            stored = await self._conversations.last_assistant_message(conversation_id)
            return ChatTurn(
                conversation_id,
                reply,
                title,
                diagnostics=diagnostics,
                message_id=stored.id if stored else None,
            )

        session = self.session_for(
            conversation_id, window=built.window, after_sequence=built.after_sequence
        )
        logger.info("Running turn on conversation=%s", conversation_id)
        try:
            result = await Runner.run(
                self.agent,
                text,
                session=session,
                context=context,
                max_turns=self._settings.max_agent_turns,
            )
        except BhishmaError:
            raise
        except MaxTurnsExceeded as exc:
            # Loop protection fired. Report it as a normal, friendly failure.
            logger.warning("Agent exceeded max turns on conversation=%s", conversation_id)
            raise AgentLoopError(detail=str(exc)) from exc
        except Exception as exc:
            raise translate_provider_error(exc) from exc

        diagnostics = self._finish(conversation_id, context, session)
        stored = await self._conversations.last_assistant_message(conversation_id)
        return ChatTurn(
            conversation_id,
            (result.final_output or "").strip(),
            title,
            memories_used=list(dict.fromkeys(context.memories_touched)),
            memories_written=list(context.memories_written),
            diagnostics=diagnostics,
            memory_action=_summarise_memory_action(context),
            message_id=stored.id if stored else None,
        )

    async def stream(
        self, conversation_id: uuid.UUID | str, message: str
    ) -> AsyncIterator[str]:
        """Run one turn, yielding text deltas as they arrive."""
        conversation_id, text, _, context, built = await self._prepare(
            conversation_id, message
        )
        if context.scope is not None and context.scope.blocked:
            reply = await self._refuse(conversation_id, text)
            self._finish_refusal(conversation_id, context)
            # Streamed in pieces so the client renders it like any other reply.
            for index, word in enumerate(reply.split(" ")):
                yield word if index == 0 else f" {word}"
            return

        session = self.session_for(
            conversation_id, window=built.window, after_sequence=built.after_sequence
        )
        logger.info("Streaming turn on conversation=%s", conversation_id)
        try:
            result = Runner.run_streamed(
                self.agent,
                text,
                session=session,
                context=context,
                max_turns=self._settings.max_agent_turns,
            )
            async for event in result.stream_events():
                if event.type == "raw_response_event" and isinstance(
                    event.data, ResponseTextDeltaEvent
                ):
                    yield event.data.delta
        except BhishmaError:
            raise
        except MaxTurnsExceeded as exc:
            logger.warning("Agent exceeded max turns on conversation=%s", conversation_id)
            raise AgentLoopError(detail=str(exc)) from exc
        except Exception as exc:
            raise translate_provider_error(exc) from exc
        finally:
            self._finish(conversation_id, context, session)

    async def start(self) -> uuid.UUID:
        """Create a fresh, untitled conversation. Costs zero provider quota."""
        summary = await self._conversations.create()
        return summary.id


def _item_text(item) -> str:
    """Plain text of one stored session item, whatever shape it has."""
    content = item.get("content") if isinstance(item, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("text")
        )
    return ""


def _record_context(diagnostics: TurnDiagnostics, built) -> None:
    """Copy the context builder's account onto the turn. Counts only."""
    diagnostics.summary_used = built.has_summary
    diagnostics.summary_covered_through = built.summary_covered_through
    diagnostics.conversation_facts_available = built.facts_available
    diagnostics.conversation_facts_used = built.facts_used
    diagnostics.summary_maintenance_triggered = built.maintenance.attempted
    diagnostics.summary_maintenance_succeeded = built.maintenance.succeeded
    diagnostics.summary_maintenance_requests = built.maintenance.requests
    diagnostics.estimated_context_tokens = built.estimated_context_tokens
    # How much of what retrieval ranked actually reached the prompt. Recorded
    # here rather than in orchestration because the budget, not the search,
    # is what decides it.
    diagnostics.knowledge_chunks_injected = built.knowledge.used
    diagnostics.knowledge_tokens_injected = built.knowledge.tokens
    diagnostics.knowledge_sources = built.knowledge.sources


def _summarise_memory_action(context: BhishmaContext) -> MemoryActionSummary | None:
    """What, if anything, this turn did to long-term memory."""
    command = context.diagnostics.deterministic_command
    if command:
        return MemoryActionSummary(action=command, success=True)
    if context.memories_written:
        return MemoryActionSummary(action="remember", success=True)
    return None
