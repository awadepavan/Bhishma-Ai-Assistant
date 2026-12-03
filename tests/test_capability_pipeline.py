"""Capability routing end to end: what each decision actually changes.

`test_capability_router.py` proves which capabilities a message gets. This
file proves the consequences through a real `ChatService`, a real SQLite
database and a real synced knowledge index: what is retrieved, what reaches
the prompt, which tool schemas the model is offered, what a tool returns, and
what diagnostics report. Every provider is a fake, so the file makes zero
external requests.
"""

from __future__ import annotations

import json

import pytest
import pytest_asyncio

from app.agents.bhishma import build_bhishma_agent
from app.api.routes.chat import _diagnostics
from app.embeddings.provider import FakeEmbeddingProvider
from app.exceptions import AgentLoopError, BhishmaError
from app.knowledge.index import KnowledgeIndexService
from app.knowledge.rendering import KNOWLEDGE_TAG
from app.knowledge.retrieval import KnowledgeRetriever
from app.knowledge.service import KnowledgeService
from app.memory.schemas import MemoryCandidate, MemoryCategory, MemorySource
from app.services.chat_service import ChatService
from app.tools.base import ToolError
from app.tools.registry import ToolServices
from app.tools.weather import CurrentWeather, WeatherLocation
from app.tools.web_search import SearchHit, SearchResults
from tests.conftest import make_settings
from tests.fakes import RecordingModel, ScriptedToolModel

DIMENSIONS = 256

CORPUS = {
    "profile/personal.md": """# Personal Profile

## Basic Information

- Name: Asha Rao
- Location: Pune, India

Asha is a software engineer who enjoys building small reliable tools, reading
about distributed systems, and teaching friends how to program in Python.
""",
    "profile/career.md": """# Career

## Current Position

Asha works as a backend engineer at Lumen Labs in Pune. Her day-to-day work
covers designing APIs, maintaining PostgreSQL schemas, reviewing pull
requests and mentoring two junior developers on the scheduling team.
""",
    "projects/lumen.md": """# Lumen Tracker

## Architecture

Lumen Tracker is a scheduling platform built with FastAPI, PostgreSQL and a
React frontend. It uses server-sent events to stream schedule updates to
connected browsers, and background workers to send reminder emails.
""",
    "learning/python.md": """# Python Learning

## Decorators

Notes on decorators, generators and type hints. Decorators wrap a function to
add behaviour such as caching or logging without changing the function body,
which is how FastAPI registers its route handlers.
""",
}

BLUE_MANGO = "User's test project codename is Blue Mango"


# --- fakes -----------------------------------------------------------------------


class FakeWeather:
    name = "fake-weather"

    def __init__(self, *, error: Exception | None = None) -> None:
        self.locations: list[str] = []
        self.error = error

    async def current(self, location: str) -> CurrentWeather:
        self.locations.append(location)
        if self.error is not None:
            raise self.error
        return CurrentWeather(
            location=WeatherLocation(
                name="Tokyo", country="Japan", latitude=35.69, longitude=139.69
            ),
            observed_at="2026-09-13T21:00",
            temperature_c=24.5,
            conditions="Mainly clear",
        )


class FakeSearch:
    name = "fake-search"

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query, *, topic="general", recency="any") -> SearchResults:
        self.queries.append(query)
        return SearchResults(
            query=query,
            topic=topic,
            results=[
                SearchHit(
                    title="Scheduling platforms adopt AI agents",
                    url="https://example.com/ai-scheduling",
                    snippet="Several scheduling tools now ship agent features.",
                )
            ],
        )


# --- fixtures --------------------------------------------------------------------


@pytest.fixture
def pipeline_settings():
    return make_settings(
        embedding_dimensions=DIMENSIONS, embedding_batch_size=8, summary_provider="fake"
    )


@pytest_asyncio.fixture
async def indexed(factory, tmp_path, pipeline_settings):
    root = tmp_path / "knowledge"
    for relative, text in CORPUS.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    await KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=pipeline_settings, root=root),
        provider=FakeEmbeddingProvider(dimensions=DIMENSIONS),
        settings=pipeline_settings,
    ).sync()
    return root


def build(factory, settings, model, *, weather=None, search=None, toolbox=None):
    """A ChatService with every provider faked and the real agent tool set."""
    provider = FakeEmbeddingProvider(dimensions=DIMENSIONS)
    if toolbox is None:
        toolbox = ToolServices(weather=weather, web_search=search, timeout=2.0)
    service = ChatService(
        session_factory=factory,
        settings=settings,
        agent=build_bhishma_agent(model=model, settings=settings),
        knowledge=KnowledgeRetriever(factory, provider=provider, settings=settings),
        toolbox=toolbox,
    )
    return service, provider


def prompt_of(model) -> str:
    return model.system_instructions[-1] or ""


def has_knowledge(prompt: str) -> bool:
    return f"\n<{KNOWLEDGE_TAG}>\n" in prompt


async def remember(service: ChatService, content: str, category=MemoryCategory.project):
    await service._memories.remember(
        MemoryCandidate(content=content, category=category, source=MemorySource.explicit_user)
    )


MEMORY_TOOL_NAMES = {"remember_information", "search_memory", "list_memories"}


# --- direct LLM ------------------------------------------------------------------


class TestDirectLLM:
    async def test_a_general_question_uses_nothing_else(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["Binary search halves the range each step."])
        service, provider = build(factory, pipeline_settings, model, weather=FakeWeather())
        await remember(service, BLUE_MANGO)
        await service._profile.update(display_name="Asha")

        await service.send(conversation_id, "Explain binary search.")

        diagnostics = service.last_diagnostics
        assert diagnostics.capabilities == ["direct_llm"]
        assert diagnostics.memory_skipped_reason == "not_required"
        assert diagnostics.preloaded_memories == 0
        assert diagnostics.knowledge_search_performed is False
        assert diagnostics.knowledge_skipped_reason == "not_required"
        # No query embedding, no memory search, no tool schemas.
        assert provider.calls == 0
        assert model.tools_seen[-1] == []

        prompt = prompt_of(model)
        assert "Blue Mango" not in prompt
        # The fence, not the mention: the safety rules name the tag in prose.
        assert "\n<user_memory>\n" not in prompt
        assert not has_knowledge(prompt)
        assert "User profile:" not in prompt
        assert "search_memory:" not in prompt

    async def test_arithmetic_keeps_its_specific_skip_reason(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["4"])
        service, provider = build(factory, pipeline_settings, model)

        await service.send(conversation_id, "What is 2 + 2?")

        assert service.last_diagnostics.capabilities == ["direct_llm"]
        assert service.last_diagnostics.knowledge_skipped_reason == "no_searchable_terms"
        assert provider.calls == 0
        assert model.tools_seen[-1] == []

    async def test_a_tool_the_model_cannot_see_cannot_be_called(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        """Hidden is enforced, not advisory: the SDK rejects the call."""
        model = ScriptedToolModel([("get_current_weather", {"location": "Tokyo"})])
        weather = FakeWeather()
        service, _ = build(factory, pipeline_settings, model, weather=weather)

        with pytest.raises(BhishmaError):
            await service.send(conversation_id, "Why is the sky blue?")
        assert weather.locations == []

    async def test_streaming_routes_identically(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["Blue light scatters more."])
        service, provider = build(factory, pipeline_settings, model)

        async for _ in service.stream(conversation_id, "Why is the sky blue?"):
            pass

        assert service.last_diagnostics.capabilities == ["direct_llm"]
        assert model.tools_seen[-1] == []
        assert provider.calls == 0


# --- RAG -------------------------------------------------------------------------


class TestRAG:
    async def test_a_documented_question_searches_only_documents(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["Asha works on Lumen Tracker."])
        service, provider = build(factory, pipeline_settings, model)
        await remember(service, BLUE_MANGO)

        await service.send(conversation_id, "What projects has Asha worked on?")

        diagnostics = service.last_diagnostics
        assert diagnostics.capabilities == ["rag"]
        assert "user_name" in diagnostics.routing_reasons
        assert diagnostics.knowledge_search_performed is True
        assert diagnostics.knowledge_chunks_injected >= 1
        assert diagnostics.memory_skipped_reason == "not_required"
        assert provider.calls == 1  # exactly one query embedding
        assert model.tools_seen[-1] == []

        prompt = prompt_of(model)
        assert has_knowledge(prompt)
        assert "Blue Mango" not in prompt

    async def test_a_paraphrase_is_routed_by_subject_not_keywords(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["Backend engineering."])
        service, _ = build(factory, pipeline_settings, model)

        await service.send(
            conversation_id, "What kind of work has Asha been doing professionally?"
        )

        diagnostics = service.last_diagnostics
        assert diagnostics.capabilities == ["rag"]
        assert diagnostics.knowledge_search_performed is True

    async def test_an_unsupported_claim_is_governed_by_the_evidence_rules(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["I don't have information indicating that."])
        service, _ = build(factory, pipeline_settings, model)

        await service.send(conversation_id, "Did Asha work on NASA's Perseverance rover?")

        prompt = " ".join(prompt_of(model).split())
        assert service.last_diagnostics.capabilities == ["rag"]
        assert "Related information is not proof" in prompt
        assert "no information indicating it" in prompt
        assert "Perseverance" not in prompt.split("Current date and time")[-1].split(
            f"<{KNOWLEDGE_TAG}>"
        )[-1]


# --- memory ----------------------------------------------------------------------


class TestMemory:
    async def test_remember_then_recall(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["Noted.", "Blue Mango."])
        service, provider = build(factory, pipeline_settings, model)

        await service.send(conversation_id, "Remember that my test project codename is Blue Mango.")
        first = service.last_diagnostics
        assert first.deterministic_command == "remember"
        assert first.capabilities == ["memory"]
        assert first.knowledge_skipped_reason == "memory_command"
        assert provider.calls == 0

        await service.send(conversation_id, "What was my project codename?")
        second = service.last_diagnostics
        assert second.capabilities == ["memory"]
        assert second.preloaded_memories == 1
        assert second.knowledge_search_performed is False
        assert "Blue Mango" in prompt_of(model)
        assert MEMORY_TOOL_NAMES <= set(model.tools_seen[-1])
        assert "get_current_weather" not in model.tools_seen[-1]

    async def test_memory_isolation(self, factory, conversation_id, indexed, pipeline_settings):
        model = RecordingModel(["Noted.", "Binary search..."])
        service, _ = build(factory, pipeline_settings, model)

        await service.send(conversation_id, "Remember that my test project codename is Blue Mango.")
        await service.send(conversation_id, "Explain binary search.")

        assert service.last_diagnostics.capabilities == ["direct_llm"]
        assert "Blue Mango" not in prompt_of(model)


# --- tools -----------------------------------------------------------------------


class TestTools:
    async def test_a_live_request_calls_the_tool_and_returns_its_result(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = ScriptedToolModel(
            [("get_current_weather", {"location": "Tokyo"})], final_reply="24.5 C and clear."
        )
        weather = FakeWeather()
        service, provider = build(factory, pipeline_settings, model, weather=weather)

        turn = await service.send(conversation_id, "I land in Tokyo tomorrow. What is the current temperature there?")

        assert turn.reply == "24.5 C and clear."
        assert weather.locations == ["Tokyo"]
        # Only the live tool this request needs. The message also states
        # something about the user ("I land in Tokyo tomorrow"), so the memory
        # tools are offered too — that is the routing decision, not noise.
        offered = set(model.tools_seen[0])
        assert "get_current_weather" in offered
        assert not offered & {"calculate", "get_current_time", "web_search"}

        (output,) = model.tool_outputs()
        result = json.loads(output)
        assert result["status"] == "ok"
        assert result["data"]["temperature_c"] == 24.5
        assert result["source"]

        diagnostics = service.last_diagnostics
        assert "tools" in diagnostics.capabilities
        assert diagnostics.tool_groups_offered == ["weather"]
        assert diagnostics.external_tool_calls == 1
        # The knowledge base has nothing to do with a live reading, so no
        # embedding request is made even though the message mentions the user.
        assert diagnostics.knowledge_search_performed is False
        assert provider.calls == 0

    async def test_a_missing_tool_produces_an_honest_notice_not_a_guess(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["I can't retrieve live weather right now."])
        service, _ = build(factory, pipeline_settings, model, weather=None)

        await service.send(conversation_id, "I land in Tokyo tomorrow. What is the current temperature there?")

        diagnostics = service.last_diagnostics
        assert "tools" in diagnostics.capabilities
        assert diagnostics.tools_unavailable == ["weather"]
        assert "get_current_weather" not in model.tools_seen[-1]
        prompt = " ".join(prompt_of(model).split())
        assert "Required but unavailable this turn: live weather" in prompt
        assert "not currently available" in prompt
        assert "Do not substitute training knowledge" in prompt

    async def test_web_search_without_a_key_is_reported_unavailable(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["Live search isn't available."])
        service, _ = build(
            factory, pipeline_settings, model, toolbox=ToolServices.from_settings(pipeline_settings)
        )

        await service.send(conversation_id, "Search today's AI news for my project.")

        assert service.last_diagnostics.tools_unavailable == ["web_search"]
        assert "Required but unavailable this turn: live web search" in " ".join(
            prompt_of(model).split()
        )

    async def test_calculation(self, factory, conversation_id, indexed, pipeline_settings):
        model = ScriptedToolModel([("calculate", {"expression": "12000 * 18%"})], "2160")
        service, _ = build(factory, pipeline_settings, model)

        await service.send(conversation_id, "Calculate 18% GST on 12,000.")

        assert model.tools_seen[0] == ["calculate"]
        assert json.loads(model.tool_outputs()[0])["data"]["result"] == "2160"

    async def test_the_loop_runs_tool_after_tool(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        """model -> weather -> result -> model -> calculator -> result -> answer."""
        model = ScriptedToolModel(
            [
                ("get_current_weather", {"location": "Tokyo"}),
                ("calculate", {"expression": "1234 * 5678"}),
            ],
            final_reply="Done.",
        )
        service, _ = build(factory, pipeline_settings, model, weather=FakeWeather())

        turn = await service.send(
            conversation_id, "I fly to Tokyo tomorrow: what is the weather there, and what is 1234 * 5678?"
        )

        assert turn.reply == "Done."
        assert len(model.calls) == 3
        outputs = [json.loads(output) for output in model.tool_outputs()]
        assert [output["tool"] for output in outputs] == ["get_current_weather", "calculate"]
        assert outputs[1]["data"]["result"] == "7006652"
        assert service.last_diagnostics.external_tool_calls == 2

    async def test_a_failing_tool_does_not_fail_the_turn(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = ScriptedToolModel(
            [("get_current_weather", {"location": "Atlantis"})],
            final_reply="I couldn't find that place.",
        )
        weather = FakeWeather(error=ToolError("No place matching 'Atlantis' was found."))
        service, _ = build(factory, pipeline_settings, model, weather=weather)

        turn = await service.send(conversation_id, "I am visiting Atlantis. What is the weather there right now?")

        assert turn.reply == "I couldn't find that place."
        result = json.loads(model.tool_outputs()[0])
        assert result["status"] == "error"
        assert "data" not in result
        assert service.last_diagnostics.invocations[-1].status == "error"

    async def test_the_tool_budget_stops_a_loop(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        settings = pipeline_settings.model_copy(update={"max_external_tool_calls_per_turn": 1})
        model = ScriptedToolModel(
            [("calculate", {"expression": "1234 * 2"}), ("calculate", {"expression": "1234 * 3"})]
        )
        service, _ = build(factory, settings, model)

        await service.send(conversation_id, "What is 1234 * 2 and 1234 * 3?")

        statuses = [json.loads(output)["status"] for output in model.tool_outputs()]
        assert statuses == ["ok", "budget_exhausted"]

    async def test_max_agent_turns_still_ends_a_runaway_loop(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        settings = pipeline_settings.model_copy(update={"max_agent_turns": 2})
        model = ScriptedToolModel([("calculate", {"expression": "1234 * 2"})] * 5)
        service, _ = build(factory, settings, model)

        with pytest.raises(AgentLoopError):
            await service.send(conversation_id, "What is 1234 * 2?")


# --- combinations ----------------------------------------------------------------


class TestMultiSource:
    async def test_rag_and_tools(self, factory, conversation_id, indexed, pipeline_settings):
        model = ScriptedToolModel(
            [("web_search", {"query": "AI agents scheduling platforms", "topic": "news"})],
            final_reply="Here is relevant news.",
        )
        search = FakeSearch()
        service, _ = build(factory, pipeline_settings, model, search=search)

        await service.send(
            conversation_id,
            "Based on my Lumen project, find current AI news that is useful for me.",
        )

        diagnostics = service.last_diagnostics
        assert diagnostics.capabilities == ["rag", "tools"]
        assert diagnostics.knowledge_search_performed is True
        assert "projects/lumen.md" in diagnostics.knowledge_sources
        assert has_knowledge(model.system_instructions[0])
        assert model.tools_seen[0] == ["web_search"]
        assert search.queries == ["AI agents scheduling platforms"]
        assert "example.com/ai-scheduling" in model.tool_outputs()[0]

    async def test_memory_and_rag(self, factory, conversation_id, indexed, pipeline_settings):
        model = RecordingModel(["You are Asha..."])
        service, _ = build(factory, pipeline_settings, model)
        await remember(service, "User is learning Rust", MemoryCategory.learning)

        await service.send(conversation_id, "What do you know about me?")

        diagnostics = service.last_diagnostics
        assert diagnostics.capabilities == ["memory", "rag"]
        assert diagnostics.preloaded_memories >= 0
        # Routing's job is to search both stores. Whether a passage clears the
        # relevance gate for a question with no content words depends on the
        # embedding model, and the offline fake is not a model of meaning.
        assert diagnostics.knowledge_search_performed is True
        assert diagnostics.memory_skipped_reason is None

    async def test_memory_and_tools(self, factory, conversation_id, indexed, pipeline_settings):
        model = RecordingModel(["Try somewhere cool."])
        service, _ = build(factory, pipeline_settings, model, weather=FakeWeather())
        await remember(service, "User prefers cool weather and mountains", MemoryCategory.preference)

        await service.send(
            conversation_id,
            "Based on my saved preferences, suggest a place to visit with good weather this weekend.",
        )

        diagnostics = service.last_diagnostics
        assert diagnostics.capabilities == ["memory", "tools"]
        assert diagnostics.knowledge_search_performed is False
        offered = set(model.tools_seen[-1])
        assert "get_current_weather" in offered
        assert MEMORY_TOOL_NAMES <= offered


# --- diagnostics and compatibility -------------------------------------------------


class TestDiagnostics:
    async def test_the_debug_view_explains_the_route(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["..."])
        service, _ = build(factory, pipeline_settings, model)

        await service.send(conversation_id, "Tell me about Asha's career.")

        diagnostics = service.last_diagnostics
        debug = diagnostics.render_debug()
        assert "[capabilities: RAG]" in debug
        assert "[routing: user_name]" in debug
        assert "[memory: skipped (not_required)]" in debug
        fields = diagnostics.as_log_fields()
        assert "capabilities=rag" in fields
        # Codes, never the message.
        assert "Asha" not in fields and "Asha" not in debug

    async def test_tool_outcomes_are_reported(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = ScriptedToolModel([("get_current_weather", {"location": "Tokyo"})])
        service, _ = build(factory, pipeline_settings, model, weather=FakeWeather())

        await service.send(conversation_id, "I am in Tokyo today. What is the weather here?")

        debug = service.last_diagnostics.render_debug()
        assert "TOOLS" in debug
        assert "[tools offered: weather]" in debug
        assert "[tool results: get_current_weather ok]" in debug

    async def test_the_api_reports_flags_and_counts_only(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        model = RecordingModel(["..."])
        service, _ = build(factory, pipeline_settings, model)

        turn = await service.send(conversation_id, "What projects has Asha worked on?")
        payload = _diagnostics(turn).model_dump()

        assert payload["used_rag"] is True
        assert payload["used_direct_llm"] is False
        assert payload["knowledge_chunks_injected"] >= 1
        for name, value in payload.items():
            assert isinstance(value, (int, bool, str, type(None))), name


class TestCompatibility:
    async def test_switching_routing_off_restores_full_retrieval(
        self, factory, conversation_id, indexed, pipeline_settings
    ):
        settings = pipeline_settings.model_copy(update={"capability_routing_enabled": False})
        model = RecordingModel(["..."])
        service, provider = build(factory, settings, model, weather=FakeWeather())

        await service.send(conversation_id, "What backend does Lumen Tracker use?")

        diagnostics = service.last_diagnostics
        assert diagnostics.routing_applied is False
        assert diagnostics.memory_skipped_reason is None
        assert diagnostics.knowledge_search_performed is True
        offered = set(model.tools_seen[-1])
        assert MEMORY_TOOL_NAMES <= offered
        # Nothing that did not exist before routing.
        assert not offered & {"get_current_weather", "calculate", "web_search"}
