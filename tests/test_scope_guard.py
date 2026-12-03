"""The scope guard: is this request about the user at all?

Two halves, matching the two things that can go wrong. The first is the rule
itself — which requests are refused — and it runs as a pure function against a
synthetic vocabulary. The second is what a refusal costs: no retrieval, no
embedding, no tool, and no request to the model.

The corpus is fictional. The user's real documents never appear in a test.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from app.agents.bhishma import build_bhishma_agent
from app.capabilities.scope import (
    SCOPE_RESPONSE,
    Scope,
    ScopeGuard,
    conversation_vocabulary,
)
from app.capabilities.vocabulary import (
    MemoryVocabulary,
    build_knowledge_vocabulary,
)
from app.embeddings.provider import FakeEmbeddingProvider
from app.knowledge.index import KnowledgeIndexService
from app.knowledge.retrieval import KnowledgeRetriever
from app.knowledge.service import KnowledgeService
from app.memory.commands import parse_command
from app.memory.schemas import MemoryCandidate, MemoryCategory, MemorySource
from app.services.chat_service import ChatService
from app.tools.registry import ToolServices
from tests.conftest import make_settings
from tests.fakes import RecordingModel, ScriptedToolModel

DIMENSIONS = 256

ROWS = [
    ("profile/personal.md", "personal", "profile", ["Personal Profile", "Basic"],
     "- Name: Asha Rao\nBased in Pune."),
    ("profile/career.md", "career", "profile", ["Career", "Current Position"],
     "Asha works as a backend engineer at Lumen Labs on scheduling software."),
    ("projects/lumen.md", "lumen", "projects", ["Lumen Tracker", "Architecture"],
     "Lumen Tracker uses FastAPI, Pydantic and PostgreSQL."),
    ("learning/ai.md", "ai", "learning", ["AI Learning", "Retrieval"],
     "Notes on RAG, chunking, embeddings and prompting for AI engineering."),
]
KNOWLEDGE = build_knowledge_vocabulary(ROWS, entity_categories=["projects"])

CORPUS = {
    "profile/personal.md": """# Personal Profile

## Basic Information

- Name: Asha Rao
- Location: Pune, India

Asha builds backend services and studies AI engineering in her own time,
mostly retrieval systems and prompting for small models.
""",
    "profile/career.md": """# Career

## Current Position

Asha works as a backend engineer at Lumen Labs in Pune, designing APIs,
maintaining PostgreSQL schemas and mentoring two junior developers on the
scheduling team.
""",
    "learning/ai.md": """# AI Learning

## Retrieval

Notes on retrieval augmented generation: chunking strategies, embeddings,
hybrid search and prompting techniques for small models.
""",
}


NO_MEMORIES = MemoryVocabulary()


class _Vocabulary:
    """A stand-in provider that counts what the guard actually reads."""

    def __init__(self, knowledge=KNOWLEDGE, memory=NO_MEMORIES) -> None:
        self._knowledge = knowledge
        self._memory = memory
        self.memory_reads = 0

    async def knowledge(self):
        return self._knowledge

    async def memory(self):
        self.memory_reads += 1
        return self._memory


async def scope_of(
    message: str,
    *,
    history: tuple[str, ...] = (),
    vocabulary: _Vocabulary | None = None,
):
    guard = ScopeGuard(vocabulary or _Vocabulary())
    return await guard.evaluate(
        message,
        command=parse_command(message),
        conversation_words=conversation_vocabulary(history),
        has_history=bool(history),
    )


# --- the rule ---------------------------------------------------------------


class TestInScope:
    @pytest.mark.parametrize(
        "message",
        [
            # personal information
            "What is my education?",
            "What projects have I worked on?",
            "What do you know about my career?",
            "What was the codename I asked you to remember?",
            # the user's work
            "How can I improve the Lumen booking system?",
            "Explain the architecture of my Bhishma project.",
            "How should I structure my AI agent?",
            # learning, answered from general knowledge
            "I'm learning prompting. Explain few-shot prompting.",
            "Help me understand Pydantic.",
            "Teach me RAG.",
            "Why would I use async/await in my AI application?",
            # advice that depends on the user
            "Which AI topic should I learn next?",
            "How should I improve my Python skills?",
            "Based on my projects, what should I practice?",
            # conversational and meta
            "hello",
            "Thanks!",
            "What can you do?",
            # general technical support: the user's domain, so not refused
            "Explain recursion.",
            "Explain binary search.",
            "Why is the sky blue?",
            "What is 2 + 2?",
        ],
    )
    async def test_requests_that_serve_the_user(self, message):
        decision = await scope_of(message)
        assert decision.scope is Scope.IN_SCOPE, decision.reason


class TestOutOfScope:
    @pytest.mark.parametrize(
        ("message", "reason"),
        [
            ("What is the capital of France?", "geography_or_civics"),
            ("Who is the president of Brazil?", "geography_or_civics"),
            ("What is the population of Argentina?", "geography_or_civics"),
            ("Tell me the history of Rome.", "history_or_trivia"),
            ("Who invented the telephone?", "history_or_trivia"),
            ("Who won yesterday's football match?", "sport_or_entertainment"),
            ("Write a random story about a dragon.", "creative_request"),
            ("Tell me a joke.", "creative_request"),
            ("What is the weather in Tokyo?", "live_request_without_context"),
        ],
    )
    async def test_requests_that_belong_to_another_world(self, message, reason):
        decision = await scope_of(message)

        assert decision.scope is Scope.OUT_OF_SCOPE
        assert decision.reason == reason


class TestContextChangesScope:
    """Scope is not read from the literal text alone."""

    async def test_a_plan_makes_a_weather_question_personal(self):
        blocked = await scope_of("What is the weather there?")
        allowed = await scope_of(
            "What is the weather there?", history=("I'm planning a trip to Tokyo.",)
        )

        assert blocked.scope is Scope.OUT_OF_SCOPE
        assert allowed.scope is Scope.IN_SCOPE
        assert allowed.reason == "conversation_continuity"

    async def test_a_follow_up_inherits_the_conversation(self):
        decision = await scope_of("What is BaseModel?", history=("I'm studying Pydantic.",))
        assert decision.scope is Scope.IN_SCOPE

    async def test_an_error_question_keeps_its_subject(self):
        decision = await scope_of(
            "What does this error mean?", history=("I'm debugging my Next.js project.",)
        )
        assert decision.scope is Scope.IN_SCOPE
        assert decision.reason == "conversation_continuity"

    async def test_the_users_own_topics_are_in_scope_on_their_own(self):
        """RAG and chunking are in their learning notes, so they need no preamble."""
        assert (await scope_of("Explain chunking.")).reason == "known_topic"
        assert (await scope_of("What projects has Asha worked on?")).reason == "user_subject"

    async def test_a_familiar_word_cannot_make_fiction_the_users_work(self):
        """Found on the real index: a stored memory shared a word with
        "write a random story about a dragon", and the guard let it through.
        Weak evidence may rescue a live request; it may not admit a category."""
        vocabulary = _Vocabulary(
            memory=MemoryVocabulary(
                words=conversation_vocabulary(["User writes stories about a dragon"])
            )
        )

        decision = await scope_of("Write a random story about a dragon.", vocabulary=vocabulary)

        assert decision.scope is Scope.OUT_OF_SCOPE
        assert decision.reason == "creative_request"

    async def test_first_person_still_overrides_a_category(self):
        """Strong evidence does admit one: this is about the user's own trip."""
        decision = await scope_of("What is the capital of the country I'm moving to?")
        assert decision.scope is Scope.IN_SCOPE

    async def test_a_remembered_topic_is_the_last_resort(self):
        """Only checked when a request otherwise looks like another world's."""
        vocabulary = _Vocabulary(
            memory=MemoryVocabulary(words=conversation_vocabulary(["User is moving to Tokyo"]))
        )

        allowed = await scope_of("What is the weather in Tokyo?", vocabulary=vocabulary)

        assert allowed.scope is Scope.IN_SCOPE
        assert allowed.reason == "remembered_topic"

    async def test_an_ordinary_question_never_reads_memory(self):
        vocabulary = _Vocabulary()
        await scope_of("Explain recursion.", vocabulary=vocabulary)
        assert vocabulary.memory_reads == 0


class TestGuardBehaviour:
    async def test_switching_it_off_returns_no_decision(self):
        guard = ScopeGuard(_Vocabulary(), enabled=False)
        assert await guard.evaluate("What is the capital of France?") is None

    async def test_a_broken_vocabulary_never_refuses(self):
        """A guard that fails closed would break the assistant."""

        class _Broken:
            async def knowledge(self):
                raise RuntimeError("database gone")

            async def memory(self):
                raise RuntimeError("database gone")

        decision = await ScopeGuard(_Broken()).evaluate("What is the capital of France?")

        assert decision.scope is Scope.IN_SCOPE
        assert decision.reason == "guard_unavailable"

    async def test_without_any_vocabulary_the_rule_still_holds(self):
        guard = ScopeGuard(None)
        assert (await guard.evaluate("Write a poem about a dragon.")).blocked
        assert not (await guard.evaluate("What is my education?")).blocked


# --- what a refusal costs ---------------------------------------------------


@pytest.fixture
def scope_settings():
    return make_settings(
        embedding_dimensions=DIMENSIONS, embedding_batch_size=8, summary_provider="fake"
    )


@pytest_asyncio.fixture
async def indexed(factory, tmp_path, scope_settings):
    root = tmp_path / "knowledge"
    for relative, text in CORPUS.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    await KnowledgeIndexService(
        factory,
        knowledge=KnowledgeService(settings=scope_settings, root=root),
        provider=FakeEmbeddingProvider(dimensions=DIMENSIONS),
        settings=scope_settings,
    ).sync()
    return root


def build(factory, settings, model, *, weather=None):
    provider = FakeEmbeddingProvider(dimensions=DIMENSIONS)
    service = ChatService(
        session_factory=factory,
        settings=settings,
        agent=build_bhishma_agent(model=model, settings=settings),
        knowledge=KnowledgeRetriever(factory, provider=provider, settings=settings),
        toolbox=ToolServices(weather=weather, web_search=None, timeout=2.0),
    )
    return service, provider


class TestRefusalIsCheap:
    async def test_nothing_runs_for_an_unrelated_request(
        self, factory, conversation_id, indexed, scope_settings
    ):
        model = RecordingModel(["should never be called"])
        service, provider = build(factory, scope_settings, model)

        turn = await service.send(conversation_id, "What is the capital of France?")

        assert turn.reply == SCOPE_RESPONSE
        # The whole point: no model request, no embedding, no retrieval.
        assert model.calls == []
        assert provider.calls == 0
        diagnostics = service.last_diagnostics
        assert diagnostics.scope_blocked is True
        assert diagnostics.scope_reason == "geography_or_civics"
        assert diagnostics.preloaded_memories == 0
        assert diagnostics.knowledge_search_performed is False
        assert diagnostics.capabilities == []
        assert diagnostics.external_tool_calls == 0

    async def test_the_refusal_is_stored_as_a_normal_turn(
        self, factory, conversation_id, indexed, scope_settings
    ):
        service, _ = build(factory, scope_settings, RecordingModel(["unused"]))

        await service.send(conversation_id, "Who won yesterday's football match?")

        messages = await service._conversations.messages(conversation_id)
        assert [message.role for message in messages] == ["user", "assistant"]
        assert messages[-1].content == SCOPE_RESPONSE

    async def test_no_tool_runs_for_an_unrelated_live_request(
        self, factory, conversation_id, indexed, scope_settings
    ):
        class _Weather:
            name = "fake"

            def __init__(self):
                self.calls = 0

            async def current(self, location):  # pragma: no cover - must not run
                self.calls += 1
                raise AssertionError("the weather tool must not be called")

        weather = _Weather()
        model = ScriptedToolModel([("get_current_weather", {"location": "Tokyo"})])
        service, _ = build(factory, scope_settings, model, weather=weather)

        turn = await service.send(conversation_id, "What is the weather in Tokyo?")

        assert turn.reply == SCOPE_RESPONSE
        assert weather.calls == 0
        assert model.calls == []

    async def test_streaming_refuses_the_same_way(
        self, factory, conversation_id, indexed, scope_settings
    ):
        model = RecordingModel(["unused"])
        service, _ = build(factory, scope_settings, model)

        chunks = [
            chunk async for chunk in service.stream(conversation_id, "Tell me a joke.")
        ]

        assert "".join(chunks) == SCOPE_RESPONSE
        assert model.calls == []
        assert service.last_diagnostics.scope_blocked is True

    async def test_an_in_scope_turn_is_untouched(
        self, factory, conversation_id, indexed, scope_settings
    ):
        model = RecordingModel(["Asha is a backend engineer."])
        service, _ = build(factory, scope_settings, model)

        turn = await service.send(conversation_id, "What projects has Asha worked on?")

        assert turn.reply == "Asha is a backend engineer."
        assert service.last_diagnostics.scope_blocked is False
        assert service.last_diagnostics.capabilities == ["rag"]

    async def test_conversation_context_rescues_a_live_request(
        self, factory, conversation_id, indexed, scope_settings
    ):
        """The spec's own example: a plan, then a weather question about it."""
        class _Weather:
            name = "fake"

            async def current(self, location):
                from app.tools.weather import CurrentWeather, WeatherLocation

                return CurrentWeather(
                    location=WeatherLocation(name="Tokyo", latitude=35.7, longitude=139.7),
                    temperature_c=24.5,
                    conditions="Mainly clear",
                )

        first, _ = build(factory, scope_settings, RecordingModel(["Noted."]))
        await first.send(conversation_id, "I'm planning a trip to Tokyo next week.")
        assert first.last_diagnostics.scope_blocked is False

        # A second service, so the weather tool is configured from the start.
        # The conversation itself is shared: it lives in the database.
        weather_model = ScriptedToolModel(
            [("get_current_weather", {"location": "Tokyo"})], final_reply="It is clear."
        )
        second, _ = build(factory, scope_settings, weather_model, weather=_Weather())

        turn = await second.send(conversation_id, "What is the weather there?")

        assert turn.reply == "It is clear."
        assert second.last_diagnostics.scope_blocked is False
        assert second.last_diagnostics.scope_reason == "conversation_continuity"

    async def test_the_guard_can_be_switched_off(
        self, factory, conversation_id, indexed, scope_settings
    ):
        settings = scope_settings.model_copy(update={"scope_guard_enabled": False})
        model = RecordingModel(["Paris."])
        service, _ = build(factory, settings, model)

        turn = await service.send(conversation_id, "What is the capital of France?")

        assert turn.reply == "Paris."
        assert service.last_diagnostics.scope_blocked is False

    async def test_a_memory_command_is_never_refused(
        self, factory, conversation_id, indexed, scope_settings
    ):
        service, _ = build(factory, scope_settings, RecordingModel(["Noted."]))
        await service._memories.remember(
            MemoryCandidate(
                content="User's codename is Blue Mango",
                category=MemoryCategory.project,
                source=MemorySource.explicit_user,
            )
        )

        await service.send(conversation_id, "Remember that my codename is Blue Mango.")

        assert service.last_diagnostics.scope_blocked is False
        assert service.last_diagnostics.scope_reason == "memory_command"


class TestVisitorsAskingAboutTheOwner:
    """Other people use Bhishma to find out about its owner.

    They write "he" and "his", never "I" and "my", and they rarely repeat his
    name. Before third person counted as a personal reference, every one of
    these was answered with no retrieval, which read to the user as a refusal.
    """

    @pytest.mark.parametrize(
        "message",
        [
            "Can you tell me about his first internship and how he performed?",
            "What projects has he worked on?",
            "Where is he working now?",
            "What is he learning?",
            "What are his technical skills?",
            "Tell me about his education.",
            "What does he want to do next in his career?",
        ],
    )
    async def test_a_question_about_him_is_in_scope(self, message):
        decision = await scope_of(message)
        assert decision.scope is Scope.IN_SCOPE, decision.reason
        assert decision.reason == "personal_reference"

    async def test_third_person_is_as_strong_as_first_person(self):
        first = await scope_of("What projects have I worked on?")
        third = await scope_of("What projects has he worked on?")
        assert first.reason == third.reason == "personal_reference"

    @pytest.mark.parametrize(
        ("message", "reason"),
        [
            ("Who won the football match yesterday?", "sport_or_entertainment"),
            ("What is the capital of France?", "geography_or_civics"),
            ("Write me a story about a dragon.", "creative_request"),
        ],
    )
    async def test_third_person_does_not_rescue_another_domain(self, message, reason):
        # "He" must not become a skeleton key. A refusal category still wins,
        # because third person is a reference to the subject, not a licence.
        decision = await scope_of(message)
        assert decision.scope is Scope.OUT_OF_SCOPE
        assert decision.reason == reason
