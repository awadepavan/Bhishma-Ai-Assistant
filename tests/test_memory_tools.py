"""Memory tools and cross-conversation memory, with a fake model.

Zero Gemini requests. The live equivalents are marked `live`.
"""

from __future__ import annotations

import json
import os

import pytest

from app.agents.bhishma import build_bhishma_agent
from app.agents.context import BhishmaContext
from app.agents.memory_tools import MEMORY_TOOLS
from app.memory.schemas import MemoryCandidate, MemoryCategory
from app.memory.service import MemoryService, ProfileService
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from tests.fakes import RecordingModel, ToolCallingModel


def _tool(name: str):
    return next(tool for tool in MEMORY_TOOLS if tool.name == name)


async def _invoke(tool, context: BhishmaContext, **arguments) -> str:
    """Call a tool exactly as the SDK does: a ToolContext plus JSON arguments."""
    from agents import RunContextWrapper
    from agents.tool_context import ToolContext

    payload = json.dumps(arguments)
    tool_context = ToolContext.from_agent_context(
        RunContextWrapper(context),
        tool_call_id="call_test_1",
        tool_name=tool.name,
        tool_arguments=payload,
    )
    return await tool.on_invoke_tool(tool_context, payload)


@pytest.fixture
def context(factory) -> BhishmaContext:
    return BhishmaContext(
        memories=MemoryService(factory),
        profile=ProfileService(factory),
        user_message="Remember that I prefer practical examples.",
    )


class TestToolSchemas:
    """The Phase 2 failure — the model inventing `projects` for `project` —
    is now impossible, because the enum is inlined into the tool schema."""

    def test_category_is_a_closed_enum(self):
        schema = _tool("remember_information").params_json_schema
        assert schema["properties"]["category"]["enum"] == [
            c.value for c in MemoryCategory
        ]

    def test_plural_category_names_are_not_valid(self):
        allowed = set(_tool("remember_information").params_json_schema["properties"]["category"]["enum"])
        assert "projects" not in allowed and "project" in allowed
        assert "preferences" not in allowed and "preference" in allowed

    def test_every_tool_is_exposed_with_a_description(self):
        names = {tool.name for tool in MEMORY_TOOLS}
        assert names == {
            "remember_information",
            "search_memory",
            "list_memories",
            "update_memory",
            "forget_memory",
            "get_user_profile",
            "update_user_profile",
        }
        assert all(tool.description for tool in MEMORY_TOOLS)

    def test_schemas_reject_unknown_arguments(self):
        schema = _tool("remember_information").params_json_schema
        assert schema["additionalProperties"] is False


class TestToolBehaviour:
    async def test_remember_information_stores(self, context):
        result = await _invoke(
            _tool("remember_information"),
            context,
            content="User prefers practical examples",
            category="preference",
            importance=0.8,
        )

        assert "Stored" in result
        assert len(await context.memories.list()) == 1

    async def test_remember_reports_a_duplicate_without_storing_twice(self, context):
        for _ in range(2):
            result = await _invoke(
                _tool("remember_information"),
                context,
                content="User prefers practical examples",
                category="preference",
                importance=0.8,
            )

        assert "Already known" in result
        assert len(await context.memories.list()) == 1

    async def test_search_memory_finds_stored_facts(self, context):
        await context.memories.remember(
            MemoryCandidate(
                content="User is learning FastAPI", category=MemoryCategory.learning
            )
        )

        result = await _invoke(_tool("search_memory"), context, query="FastAPI", limit=5)

        assert "FastAPI" in result
        # Ids and scores must not leak into what the model sees.
        assert "confidence" not in result.lower()

    async def test_search_memory_is_honest_when_empty(self, context):
        result = await _invoke(_tool("search_memory"), context, query="anything", limit=5)
        assert "No stored memories" in result

    async def test_forget_memory_deactivates(self, context):
        await _invoke(
            _tool("remember_information"),
            context,
            content="User prefers Java",
            category="preference",
            importance=0.6,
        )

        result = await _invoke(_tool("forget_memory"), context, description="prefers Java")

        assert "Forgotten" in result
        assert await context.memories.list() == []

    async def test_update_memory_corrects_a_fact(self, context):
        await _invoke(
            _tool("remember_information"),
            context,
            content="User prefers Java",
            category="preference",
            importance=0.6,
        )
        stored = (await context.memories.list())[0]

        result = await _invoke(
            _tool("update_memory"),
            context,
            memory_id=str(stored.id),
            content="User prefers Python",
        )

        assert "Updated" in result
        assert [m.content for m in await context.memories.list()] == ["User prefers Python"]

    async def test_update_memory_rejects_a_bad_id_gracefully(self, context):
        result = await _invoke(
            _tool("update_memory"), context, memory_id="not-a-uuid", content="x"
        )
        assert "not valid" in result

    async def test_profile_tools_round_trip(self, context):
        await _invoke(
            _tool("update_user_profile"), context, display_name="Pavan", occupation="AI Engineer"
        )

        result = await _invoke(_tool("get_user_profile"), context)

        assert "Pavan" in result and "AI Engineer" in result

    async def test_empty_profile_is_reported_honestly(self, context):
        assert "empty" in (await _invoke(_tool("get_user_profile"), context)).lower()

    async def test_tools_never_store_their_own_json(self, context):
        """Tool payloads must never become personal memories."""
        result = await _invoke(
            _tool("remember_information"),
            context,
            content='{"query": "current project", "category": "project"}',
            category="project",
            importance=0.5,
        )

        assert "Not stored" in result
        assert await context.memories.list() == []


class TestMemoryInChatTurns:
    def _service(self, factory, model):
        return ChatService(
            conversations=ConversationService(factory),
            session_factory=factory,
            agent=build_bhishma_agent(model=model),
            memories=MemoryService(factory),
            profile=ProfileService(factory),
        )

    async def test_relevant_memories_are_injected_into_instructions(self, factory):
        await MemoryService(factory).remember(
            MemoryCandidate(
                content="User prefers practical examples",
                category=MemoryCategory.preference,
            )
        )
        model = RecordingModel(["Here is an example."])
        service = self._service(factory, model)
        conversation_id = await service.start()

        # Previously "Explain decorators". Capability routing keeps memory out
        # of general questions, so relevance is now shown on a personal one.
        turn = await service.send(conversation_id, "What kind of examples do I prefer?")

        instructions = model.system_instructions[0]
        assert "User prefers practical examples" in instructions
        assert turn.memories_used  # reported back to the caller

    async def test_irrelevant_memories_are_not_injected(self, factory):
        memories = MemoryService(factory)
        await memories.remember(
            MemoryCandidate(content="User enjoys hiking", category=MemoryCategory.interest)
        )
        model = RecordingModel(["4"])
        service = self._service(factory, model)
        conversation_id = await service.start()

        await service.send(conversation_id, "What is 2 + 2?")

        # A trivial arithmetic question must not drag in personal context.
        assert "hiking" not in model.system_instructions[0]

    async def test_no_memories_means_no_context_block(self, factory):
        model = RecordingModel(["hello"])
        service = self._service(factory, model)
        conversation_id = await service.start()

        await service.send(conversation_id, "hello")

        assert "Relevant user context" not in model.system_instructions[0]

    async def test_memory_retrieval_costs_no_extra_model_call(self, factory):
        """One user message must produce exactly one model request."""
        memories = MemoryService(factory)
        await memories.remember(
            MemoryCandidate(
                content="User prefers practical examples", category=MemoryCategory.preference
            )
        )
        model = RecordingModel(["ok"])
        service = self._service(factory, model)
        conversation_id = await service.start()

        await service.send(conversation_id, "Explain decorators with examples")

        assert len(model.calls) == 1


class TestCrossConversationMemory:
    """The defining Phase 4 behaviour: memory crosses conversations, raw
    history does not."""

    def _service(self, factory, model):
        return ChatService(
            conversations=ConversationService(factory),
            session_factory=factory,
            agent=build_bhishma_agent(model=model, tools=MEMORY_TOOLS),
            memories=MemoryService(factory),
            profile=ProfileService(factory),
        )

    async def test_a_fact_learned_in_one_conversation_reaches_another(self, factory):
        remembering = ToolCallingModel(
            tool_name="remember_information",
            arguments={
                "content": "User is building a personal AI assistant called Bhishma",
                "category": "project",
                "importance": 0.9,
            },
            final_reply="Noted.",
        )
        service_a = self._service(factory, remembering)
        conversation_a = await service_a.start()
        await service_a.send(
            conversation_a, "Remember that I'm building a personal AI assistant called Bhishma."
        )

        # A brand-new conversation, with no shared history at all.
        plain = RecordingModel(["Bhishma."])
        service_b = self._service(factory, plain)
        conversation_b = await service_b.start()
        await service_b.send(conversation_b, "What personal AI project am I working on?")

        assert "Bhishma" in plain.system_instructions[0]

    async def test_raw_conversation_history_does_not_leak(self, factory):
        """A passing detail in conversation A must not appear in conversation B."""
        model_a = RecordingModel(["Understood."])
        service_a = self._service(factory, model_a)
        conversation_a = await service_a.start()
        await service_a.send(
            conversation_a, "My secret test number for this conversation is 84723."
        )

        model_b = RecordingModel(["I do not know that."])
        service_b = self._service(factory, model_b)
        conversation_b = await service_b.start()
        await service_b.send(conversation_b, "What test number did I mention?")

        everything_seen = model_b.received_text(0) + model_b.system_instructions[0]
        assert "84723" not in everything_seen

    async def test_forgetting_removes_a_fact_from_future_conversations(self, factory):
        memories = MemoryService(factory)
        await memories.remember(
            MemoryCandidate(
                content="User prefers practical examples when learning programming",
                category=MemoryCategory.preference,
            )
        )
        await memories.forget_matching("practical examples")

        model = RecordingModel(["I do not have that stored."])
        service = self._service(factory, model)
        conversation_id = await service.start()
        await service.send(conversation_id, "What learning preference do you remember?")

        assert "practical examples" not in model.system_instructions[0]


@pytest.mark.live
@pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="live tests disabled")
class TestLiveMemory:
    """Opt-in: RUN_LIVE_TESTS=1 pytest -m live. Consumes real quota."""

    async def test_memory_crosses_conversations_against_real_gemini(self, factory):
        conversations = ConversationService(factory)
        memories = MemoryService(factory)
        profile = ProfileService(factory)

        service = ChatService(
            conversations=conversations,
            session_factory=factory,
            memories=memories,
            profile=profile,
        )

        first = await service.start()
        await service.send(
            first, "Remember that my favourite programming language is Python."
        )
        assert await memories.list(), "nothing was stored"

        second = await service.start()
        turn = await service.send(
            second, "What programming language do I prefer? Answer in one word."
        )

        assert "python" in turn.reply.lower()
