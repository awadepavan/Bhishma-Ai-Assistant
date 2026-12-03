"""Capability routing, as a pure function of message and vocabulary.

No database and no provider: the vocabulary is built from synthetic rows, so
every decision here is reproducible and a failure names exactly which rule
broke. The corpus is fictional — the user's real documents never appear in a
committed test.

The end-to-end consequences of these decisions (what is retrieved, which tool
schemas reach the model, what the prompt says) are in
`test_capability_pipeline.py`.
"""

from __future__ import annotations

import pytest

from app.capabilities.models import Capability, CapabilityDecision, ToolGroup
from app.capabilities.router import (
    CapabilityRouter,
    decide,
    find_anchors,
    is_specific_identifier,
)
from app.capabilities.signals import extract_signals, stem, stemmed_words
from app.capabilities.vocabulary import (
    KnowledgeVocabulary,
    MemoryVocabulary,
    build_knowledge_vocabulary,
)
from app.memory.commands import parse_command

ROWS = [
    ("profile/personal.md", "personal", "profile", ["Personal Profile", "Basic Information"],
     "- Name: Asha Rao\n- Location: Pune\nShe also goes by Ash."),
    ("profile/career.md", "career", "profile", ["Career", "Current Position"],
     "Asha works as a backend engineer at Lumen Labs, building scheduling software."),
    ("profile/education.md", "education", "profile", ["Education", "Degree"],
     "Bachelor of Computer Applications, 2021."),
    ("projects/lumen.md", "lumen", "projects", ["Lumen Tracker", "Architecture"],
     "Lumen Tracker uses FastAPI and PostgreSQL. The chat route is /api/v1/chat/stream."),
    ("projects/bhishma.md", "bhishma", "projects", ["Bhishma AI Assistant", "Technologies"],
     "A personal AI assistant built with Python, Gemini and SQLite."),
    ("projects/other-projects.md", "other-projects", "projects", ["Other Projects", "SEO"],
     "Search engine optimisation work for small hotels. Property ID 35658."),
    ("learning/python.md", "python", "learning", ["Python Learning", "Decorators"],
     "Studying decorators, generators and type hints in Python."),
    ("preferences/learning-style.md", "learning-style", "preferences",
     ["Learning Style", "Hands-on"], "Learns best from practical examples and small projects."),
]

KNOWLEDGE = build_knowledge_vocabulary(ROWS, entity_categories=["projects"])

BLUE_MANGO = ("User's test project codename is Blue Mango",)
EVERY_TOOL = frozenset(
    {ToolGroup.calculator, ToolGroup.clock, ToolGroup.weather, ToolGroup.web_search}
)
NO_WEB_SEARCH = EVERY_TOOL - {ToolGroup.web_search}


def memory_of(*facts: str) -> MemoryVocabulary:
    words: set[str] = set()
    for fact in facts:
        words |= stemmed_words(fact)
    return MemoryVocabulary(words=frozenset(words), memories=len(facts))


def route(
    message: str,
    *,
    memories: tuple[str, ...] = (),
    tools: frozenset[ToolGroup] = EVERY_TOOL,
    knowledge: KnowledgeVocabulary = KNOWLEDGE,
) -> CapabilityDecision:
    signals = extract_signals(message)
    return decide(
        signals,
        anchors=find_anchors(signals, knowledge),
        knowledge=knowledge,
        memory=memory_of(*memories),
        command=parse_command(message),
        available_tools=tools,
    )


# --- the four paths --------------------------------------------------------------


class TestDirectLLM:
    @pytest.mark.parametrize(
        "message",
        [
            "What is 2 + 2?",
            "What is recursion?",
            "Why is the sky blue?",
            "Explain decorators in Python.",
            "How does binary search work?",
            "Explain binary search.",
            "What is Python?",
            "What is FastAPI?",
            "What is GST?",
            "Tell me about recursion",
            "Can I use SQLite with FastAPI?",
            "How do I bake sourdough bread?",
            "What is the temperature parameter in LLMs?",
            "Hi Bhishma, what is recursion?",
            "hello",
            "Thanks!",
            "Where were we?",
        ],
    )
    def test_general_questions_use_nothing_else(self, message):
        decision = route(message, memories=BLUE_MANGO)

        assert decision.capabilities == [Capability.DIRECT_LLM], decision.reasons
        assert not decision.use_memory
        assert not decision.use_rag
        assert not decision.use_tools

    def test_a_topic_the_user_studies_is_still_a_general_question(self):
        """`learning/python.md` exists; "What is Python?" is not about the user."""
        assert "python" in KNOWLEDGE.words
        assert route("What is Python?").use_direct_llm


class TestRAG:
    @pytest.mark.parametrize(
        ("message", "reason"),
        [
            ("What projects has Asha worked on?", "user_name"),
            ("Tell me about Asha's career.", "user_name"),
            ("What technologies has Ash used?", "user_name"),
            ("What kind of work has Asha been doing professionally?", "user_name"),
            ("What is Lumen Tracker?", "entity_mention"),
            ("What does the lumen documentation say?", "entity_mention"),
            ("What does the Bhishma project documentation say?", "entity_mention"),
            ("What does /api/v1/chat/stream do?", "identifier_match"),
            ("35658", "identifier_match"),
            ("Tell me about my education", "knowledge_terms"),
        ],
    )
    def test_documented_knowledge_routes_to_rag(self, message, reason):
        decision = route(message)

        assert decision.use_rag, decision.reasons
        assert reason in decision.reasons
        assert not decision.use_tools

    def test_a_paraphrase_needs_no_shared_keyword(self):
        """Routing only has to recognise the subject. Matching "professionally"
        to a career section is semantic retrieval's job, after routing."""
        decision = route("What kind of work has Asha been doing professionally?")
        assert decision.capabilities == [Capability.RAG]

    def test_an_unsupported_claim_is_still_checked_against_the_documents(self):
        decision = route("Did Asha work on NASA's Perseverance rover?")
        assert decision.capabilities == [Capability.RAG]

    def test_general_acronyms_do_not_anchor_to_documents(self):
        """Found on the real index: "AI" and the "000" of "12,000" did."""
        assert not route("Search today's AI news.").use_rag
        assert not route("Calculate 18% GST on 12,000.").use_rag

    def test_a_project_named_like_the_assistant_needs_a_project_cue(self):
        assert not route("Hi Bhishma, what is recursion?").use_rag
        assert route("What stack does the Bhishma project use?").use_rag


class TestMemory:
    @pytest.mark.parametrize(
        "message",
        [
            "What was my project codename?",
            "What was my test project codename?",
            "What do you remember about my preferences?",
            "What did I tell you yesterday?",
            "Remember that my test project codename is Blue Mango.",
            "Forget my Python preference.",
            "I'm learning Rust now.",
        ],
    )
    def test_memory_questions_and_statements_route_to_memory(self, message):
        decision = route(message, memories=BLUE_MANGO)

        assert decision.use_memory, decision.reasons
        assert not decision.use_tools

    def test_the_codename_question_does_not_search_documents(self):
        decision = route("What was my project codename?", memories=BLUE_MANGO)
        assert decision.capabilities == [Capability.MEMORY]
        assert "memory_terms" in decision.reasons

    def test_an_explicit_command_never_searches_documents(self):
        decision = route("Remember that my test project codename is Blue Mango.")
        assert decision.capabilities == [Capability.MEMORY]
        assert "memory_command_remember" in decision.reasons

    def test_a_statement_inside_a_question_still_reaches_memory(self):
        decision = route("I prefer short answers. What is recursion?")
        assert decision.use_memory
        assert "personal_statement" in decision.reasons

    def test_memory_isolation(self):
        """Blue Mango is stored; binary search has nothing to do with it."""
        assert route("Explain binary search.", memories=BLUE_MANGO).use_direct_llm


class TestTools:
    @pytest.mark.parametrize(
        ("message", "group"),
        [
            ("What is the current temperature in Tokyo?", ToolGroup.weather),
            ("What's the weather like in Lisbon?", ToolGroup.weather),
            ("Is it raining in Mumbai right now?", ToolGroup.weather),
            ("Calculate 18% GST on 12,000.", ToolGroup.calculator),
            ("What is 1234 * 5678?", ToolGroup.calculator),
            ("What time is it in Tokyo?", ToolGroup.clock),
            ("Search today's AI news.", ToolGroup.web_search),
            ("What is the latest Python release?", ToolGroup.web_search),
        ],
    )
    def test_live_and_computed_requests_route_to_tools(self, message, group):
        decision = route(message)

        assert decision.capabilities == [Capability.TOOLS], decision.reasons
        assert decision.tool_groups == frozenset({group})

    def test_trivial_arithmetic_is_not_a_tool_call(self):
        assert route("What is 2 + 2?").use_direct_llm

    def test_binary_search_is_not_a_web_search(self):
        assert route("How does binary search work?").use_direct_llm

    def test_a_missing_tool_is_reported_not_silently_dropped(self):
        decision = route("Search today's AI news.", tools=NO_WEB_SEARCH)

        assert decision.use_tools
        assert decision.tool_groups == frozenset()
        assert decision.unavailable_tools == frozenset({ToolGroup.web_search})
        assert "tool_unavailable" in decision.reasons

    def test_actions_are_recognised_even_though_none_exist(self):
        decision = route("Check current villa availability.")
        assert decision.unavailable_tools == frozenset({ToolGroup.actions})
        # "current" belongs to the action, not to a web search.
        assert ToolGroup.web_search not in decision.tool_groups

    def test_the_users_own_current_work_is_not_news(self):
        decision = route("What is my current project?")
        assert ToolGroup.web_search not in decision.tool_groups


class TestCombinations:
    def test_memory_and_rag(self):
        decision = route("What do you know about me?", memories=BLUE_MANGO)
        assert decision.capabilities == [Capability.MEMORY, Capability.RAG]

    def test_memory_and_rag_from_an_explicit_comparison(self):
        decision = route(
            "Compare what you remember about my learning with my documented notes",
            memories=("User is learning Rust",),
        )
        assert decision.capabilities == [Capability.MEMORY, Capability.RAG]

    def test_rag_and_tools(self):
        decision = route("Based on my Lumen project, find current AI news that is useful for me.")
        assert decision.capabilities == [Capability.RAG, Capability.TOOLS]
        assert decision.tool_groups == frozenset({ToolGroup.web_search})

    def test_memory_and_tools(self):
        decision = route(
            "Based on my saved preferences, suggest a place to visit with good weather this weekend.",
            memories=("User prefers mountains and cool weather",),
        )
        assert Capability.MEMORY in decision.capabilities
        assert Capability.TOOLS in decision.capabilities
        assert decision.tool_groups == frozenset({ToolGroup.weather})

    def test_memory_rag_and_tools(self):
        decision = route(
            "What do you remember about my Lumen project, and what is the latest FastAPI release?",
            memories=("User leads the Lumen project",),
        )
        assert decision.capabilities == [Capability.MEMORY, Capability.RAG, Capability.TOOLS]


# --- the decision object --------------------------------------------------------


class TestDecision:
    def test_flags_are_derived_and_cannot_contradict(self):
        assert CapabilityDecision().use_direct_llm
        assert CapabilityDecision().label() == "DIRECT_LLM"
        tools = CapabilityDecision(unavailable_tools=frozenset({ToolGroup.weather}))
        assert tools.use_tools and not tools.use_direct_llm
        assert CapabilityDecision(use_memory=True, use_rag=True).label() == "MEMORY + RAG"

    def test_serialises_with_the_derived_flags(self):
        dumped = CapabilityDecision(use_rag=True).model_dump()
        assert dumped["use_rag"] is True
        assert dumped["use_direct_llm"] is False
        assert dumped["use_tools"] is False

    def test_reasons_are_codes_never_message_text(self):
        decision = route("Tell me about Asha's career at Lumen Labs.")
        joined = " ".join(decision.reasons).lower()
        for word in ("asha", "career", "lumen", "labs"):
            assert word not in joined


# --- vocabulary ------------------------------------------------------------------


class TestVocabulary:
    def test_names_come_from_profile_documents(self):
        assert {"asha", "rao", "ash"} <= KNOWLEDGE.user_names

    def test_aliases_can_be_configured(self):
        vocabulary = build_knowledge_vocabulary([], entity_categories=["projects"], aliases=["Kay"])
        assert "kay" in vocabulary.user_names

    def test_the_assistant_is_never_taken_for_the_user(self):
        rows = [("profile/p.md", "p", "profile", ["P"], "- Name: Bhishma")]
        assert build_knowledge_vocabulary(rows, entity_categories=[]).user_names == frozenset()

    def test_entities_come_only_from_entity_categories(self):
        assert {"lumen", "bhishma"} <= KNOWLEDGE.entity_terms
        assert "python" not in KNOWLEDGE.entity_terms
        # Organisational file names name nothing.
        assert "other" not in KNOWLEDGE.entity_terms
        assert "lumen tracker" in KNOWLEDGE.entity_phrases

    def test_identifiers_are_collected(self):
        assert "35658" in KNOWLEDGE.identifiers
        assert "api/v1/chat/stream" in KNOWLEDGE.identifiers

    @pytest.mark.parametrize(
        ("identifier", "specific"),
        [
            ("ai", False),
            ("fastapi", False),
            ("next.js", False),
            ("2026", False),
            ("000", False),
            ("35658", True),
            ("api/v1/chat/stream", True),
            ("knowledge_embeddings", True),
            ("gemini-embedding-001", True),
        ],
    )
    def test_only_specific_identifiers_anchor(self, identifier, specific):
        assert is_specific_identifier(identifier) is specific

    def test_stemming_is_symmetric(self):
        assert stem("projects") == stem("project")
        assert stem("technologies") == stem("technology")
        assert stem("working") == stem("work")
        assert stem("status") == "status"


# --- the async router ------------------------------------------------------------


class _CountingVocabulary:
    def __init__(self, knowledge: KnowledgeVocabulary, memory: MemoryVocabulary) -> None:
        self._knowledge = knowledge
        self._memory = memory
        self.memory_reads = 0

    async def knowledge(self) -> KnowledgeVocabulary:
        return self._knowledge

    async def memory(self) -> MemoryVocabulary:
        self.memory_reads += 1
        return self._memory


class TestRouter:
    async def test_a_general_question_never_reads_memory(self):
        """Performance: routing "Explain binary search" costs no memory query."""
        vocabulary = _CountingVocabulary(KNOWLEDGE, memory_of(*BLUE_MANGO))
        router = CapabilityRouter(vocabulary, available_tools=EVERY_TOOL)

        decision = await router.route("Explain binary search.")

        assert decision.use_direct_llm
        assert vocabulary.memory_reads == 0

    async def test_a_personal_question_reads_memory_once(self):
        vocabulary = _CountingVocabulary(KNOWLEDGE, memory_of(*BLUE_MANGO))
        router = CapabilityRouter(vocabulary, available_tools=EVERY_TOOL)

        decision = await router.route("What was my project codename?")

        assert decision.capabilities == [Capability.MEMORY]
        assert vocabulary.memory_reads == 1

    async def test_without_vocabulary_routing_still_works(self):
        router = CapabilityRouter(None, available_tools=EVERY_TOOL)
        assert (await router.route("What is the weather in Tokyo?")).tool_groups == frozenset(
            {ToolGroup.weather}
        )


# --- the second audience ---------------------------------------------------------
#
# Bhishma is used both by its owner and by other people asking about him. The
# two groups never phrase a question the same way, and before `about_user`
# existed every third-person question routed to DIRECT_LLM with no retrieval at
# all — so "tell me about his first internship" was answered with nothing.


class TestThirdPerson:
    @pytest.mark.parametrize(
        "message",
        [
            "Can you tell me about his first internship and how he performed?",
            "What projects has he worked on?",
            "What is he learning at the moment?",
            "Where does he work now?",
            "What technologies does he use in his projects?",
        ],
    )
    def test_a_question_about_him_retrieves(self, message):
        decision = route(message)
        assert not decision.use_direct_llm, message
        assert decision.use_rag or decision.use_memory, message

    def test_the_same_question_routes_the_same_in_either_person(self):
        first = route("What projects have I worked on?")
        third = route("What projects has he worked on?")
        assert first.capabilities == third.capabilities

    def test_a_broad_question_about_him_concerns_every_store(self):
        decision = route("What do you know about him?")
        assert decision.use_memory and decision.use_rag

    def test_his_latest_project_is_not_a_web_search(self):
        # The possessive exclusion has to cover "his" as well as "my",
        # otherwise every visitor asking about recent work triggers a search.
        decision = route("What is his latest project?")
        assert ToolGroup.web_search not in decision.tool_groups

    def test_what_is_he_doing_recently_is_not_a_web_search(self):
        decision = route("What has he been working on recently?")
        assert ToolGroup.web_search not in decision.tool_groups

    def test_a_visitor_statement_is_not_a_personal_statement(self):
        # Only the subject may state facts about himself. A visitor asserting
        # one must not look like something worth storing.
        signals = extract_signals("He prefers Python over Java.")
        assert signals.third_person
        assert not signals.personal_statement

    @pytest.mark.parametrize(
        "message",
        [
            "What is recursion?",
            "Explain binary search.",
            "What is 2 + 2?",
        ],
    )
    def test_general_questions_are_unaffected(self, message):
        assert route(message).use_direct_llm, message

    def test_they_is_not_treated_as_a_reference_to_him(self):
        # "They" is far more often plural or generic than a reference to the
        # subject, and a false positive sends an unrelated question to
        # retrieval.
        assert not extract_signals("How do they handle rate limiting?").third_person
