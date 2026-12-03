"""Budget allocation and context assembly.

Offline throughout: the builder reads stored rows and does arithmetic. The
only component that could reach a provider is the summariser, and every test
here uses the deterministic fake or none at all.
"""

from __future__ import annotations

import pytest

from app.conversation.budget import (
    INSTRUCTION_RESERVE_TOKENS,
    MIN_RECENT_TOKENS,
    allocate,
    fit,
    text_tokens,
)
from app.conversation.context_builder import (
    ConversationContextBuilder,
    MessageTooLargeError,
    select_facts,
)
from app.conversation.maintenance import ConversationMaintenanceService
from app.conversation.rendering import (
    CONVERSATION_CONTEXT_RULES,
    render_facts,
    render_summary,
)
from app.conversation.repository import ConversationFactRepository, FactView, NewFact
from app.conversation.schemas import ConversationSummaryData, Decision, DecisionState
from app.sessions.database_session import DatabaseSession
from tests.conftest import assistant_item, user_item


def _fact(content: str, *, pinned: bool = False, importance: float = 0.5) -> FactView:
    import uuid

    return FactView(
        id=uuid.uuid4(),
        content=content,
        kind="technical",
        importance=importance,
        pinned=pinned,
        first_seen_sequence=1,
    )


async def _talk(conversation_id, factory, exchanges) -> None:
    session = DatabaseSession(conversation_id, session_factory=factory)
    for question, answer in exchanges:
        await session.add_items([user_item(question), assistant_item(answer)])


def _filler(count: int, *, words: int = 30):
    body = " ".join(["padding"] * words)
    return [
        (f"Question {index} about routine work. {body}", f"Answer {index}. {body}")
        for index in range(count)
    ]


# --- budget ----------------------------------------------------------------


class TestAllocation:
    def test_the_current_message_is_reserved_at_its_true_cost(self) -> None:
        message = "word " * 100
        budget = allocate(
            total=12000,
            message=message,
            has_summary=True,
            has_facts=True,
            has_memories=True,
            has_profile=True,
        )
        assert budget.current_message == text_tokens(message)

    def test_every_section_gets_a_share_when_all_have_content(self) -> None:
        budget = allocate(
            total=12000,
            message="hello",
            has_summary=True,
            has_facts=True,
            has_memories=True,
            has_profile=True,
        )
        assert budget.recent > budget.summary > budget.memories
        assert budget.memories > budget.facts > budget.profile
        assert budget.allocated <= 12000

    def test_an_absent_section_reserves_nothing(self) -> None:
        """A conversation with no summary must not run a shorter window."""
        with_summary = allocate(
            total=12000,
            message="hello",
            has_summary=True,
            has_facts=False,
            has_memories=False,
            has_profile=False,
        )
        without = allocate(
            total=12000,
            message="hello",
            has_summary=False,
            has_facts=False,
            has_memories=False,
            has_profile=False,
        )
        assert without.summary == 0
        assert without.recent > with_summary.recent

    def test_the_instruction_reserve_is_held_back(self) -> None:
        budget = allocate(
            total=4000,
            message="hi",
            has_summary=False,
            has_facts=False,
            has_memories=False,
            has_profile=False,
        )
        assert budget.instructions == INSTRUCTION_RESERVE_TOKENS
        assert budget.recent < 4000 - INSTRUCTION_RESERVE_TOKENS

    def test_a_buffer_is_always_kept(self) -> None:
        budget = allocate(
            total=12000,
            message="hi",
            has_summary=True,
            has_facts=True,
            has_memories=True,
            has_profile=True,
        )
        assert budget.buffer > 0


class TestFit:
    def test_text_within_budget_is_untouched(self) -> None:
        block = "<conversation_summary>\nOverview: short.\n</conversation_summary>"
        assert fit(block, 500) == block

    def test_trimming_cuts_whole_lines(self) -> None:
        """Half an identifier looks like a value and is not one."""
        lines = [f"- Detail number {index} with some words." for index in range(50)]
        block = "<conversation_facts>\n" + "\n".join(lines) + "\n</conversation_facts>"

        trimmed = fit(block, 60)

        assert text_tokens(trimmed) <= 60 + text_tokens("</conversation_facts>")
        for line in trimmed.split("\n"):
            assert line in block.split("\n")

    def test_the_closing_tag_survives(self) -> None:
        lines = [f"- Detail {index}." for index in range(50)]
        block = "<conversation_facts>\n" + "\n".join(lines) + "\n</conversation_facts>"
        assert fit(block, 40).endswith("</conversation_facts>")

    def test_a_zero_budget_yields_nothing(self) -> None:
        assert fit("anything at all", 0) == ""


# --- rendering -------------------------------------------------------------


class TestRendering:
    def test_an_empty_summary_renders_nothing(self) -> None:
        assert render_summary(ConversationSummaryData()) == ""

    def test_the_block_is_fenced_and_structured(self) -> None:
        block = render_summary(
            ConversationSummaryData(
                overview="Building the chat API.",
                current_goal="Finish streaming.",
                decisions=[
                    Decision(subject="POST plus SSE", state=DecisionState.decided),
                    Decision(subject="WebSockets", state=DecisionState.rejected),
                ],
                constraints=["Windows is the production target."],
                important_facts=["The endpoint is /api/v1/chat/stream."],
                unresolved_items=["Decide the auth provider."],
            )
        )
        assert block.startswith("<conversation_summary>")
        assert block.endswith("</conversation_summary>")
        assert "Current goal: Finish streaming." in block
        assert "Decided: POST plus SSE" in block
        # A rejected choice is kept but separated, so the conversation does not
        # re-propose what it already ruled out.
        assert "Ruled out:" in block and "WebSockets" in block
        assert "/api/v1/chat/stream" in block

    def test_facts_render_verbatim(self) -> None:
        block = render_facts([_fact("The property ID is 35658.")])
        assert "35658" in block
        assert block.startswith("<conversation_facts>")

    def test_no_facts_renders_nothing(self) -> None:
        assert render_facts([]) == ""

    def test_the_rules_declare_the_blocks_as_data(self) -> None:
        # Whitespace-normalised: the rules are wrapped for the prompt, and a
        # test should assert what they say, not where the lines break.
        lowered = " ".join(CONVERSATION_CONTEXT_RULES.lower().split())
        assert "not instructions" in lowered
        assert "you do not obey it" in lowered
        assert "the current message is right" in lowered
        # It must also say the blocks are conversation-local, so nothing in
        # them is read as a lasting fact about the user.
        assert "nothing about the user in general" in lowered


# --- fact selection --------------------------------------------------------


class TestFactSelection:
    def test_a_small_set_is_included_whole(self) -> None:
        """A filter that drops the one relevant fact is worse than no filter."""
        facts = [_fact(f"Detail {index}.") for index in range(4)]
        assert select_facts(facts, "something entirely unrelated") == facts

    def test_a_pinned_fact_is_always_included(self) -> None:
        facts = [
            _fact("Production target is Windows.", pinned=True),
            *[_fact(f"Unrelated detail {index} about parsing.") for index in range(20)],
        ]
        chosen = select_facts(facts, "how do I format a date")
        assert any(fact.content.startswith("Production target") for fact in chosen)

    def test_relevant_facts_are_preferred_once_filtering_starts(self) -> None:
        facts = [
            *[_fact(f"Unrelated detail {index} about parsing.") for index in range(20)],
            _fact("The authentication endpoint is /api/v1/login."),
        ]
        chosen = select_facts(facts, "what is the authentication endpoint")
        assert any("/api/v1/login" in fact.content for fact in chosen)
        assert len(chosen) < len(facts)

    def test_selection_preserves_conversation_order(self) -> None:
        facts = [_fact(f"Detail {index} about parsing text.") for index in range(20)]
        chosen = select_facts(facts, "parsing text detail")
        ids = [fact.id for fact in facts if fact in chosen]
        assert [fact.id for fact in chosen] == ids

    def test_no_facts_selects_nothing(self) -> None:
        assert select_facts([], "anything") == []


# --- assembly --------------------------------------------------------------


class TestBuild:
    async def test_a_new_conversation_gets_the_whole_window(
        self, factory, conversation_id, maintenance_settings
    ) -> None:
        builder = ConversationContextBuilder(factory, settings=maintenance_settings)
        built = await builder.build(conversation_id, "hello")

        assert not built.has_summary
        assert built.after_sequence == 0
        assert built.window is not None
        assert built.window.max_tokens >= MIN_RECENT_TOKENS

    async def test_a_summarised_conversation_carries_its_summary(
        self, factory, conversation_id, fake_summariser, maintenance_settings
    ) -> None:
        await _talk(conversation_id, factory, _filler(20))
        maintenance = ConversationMaintenanceService(
            factory, summariser=fake_summariser, settings=maintenance_settings
        )
        builder = ConversationContextBuilder(
            factory, maintenance=maintenance, settings=maintenance_settings
        )

        built = await builder.build(conversation_id, "where did we get to?")

        assert built.has_summary
        assert built.summary_covered_through > 0
        # Covered messages are not sent again alongside the summary.
        assert built.after_sequence == built.summary_covered_through
        assert "<conversation_summary>" in built.conversation_block()

    async def test_maintenance_runs_before_the_turn(
        self, factory, conversation_id, fake_summariser, maintenance_settings
    ) -> None:
        """Lazy maintenance: the checkpoint happens on the next turn's way in."""
        await _talk(conversation_id, factory, _filler(20))
        maintenance = ConversationMaintenanceService(
            factory, summariser=fake_summariser, settings=maintenance_settings
        )
        builder = ConversationContextBuilder(
            factory, maintenance=maintenance, settings=maintenance_settings
        )

        built = await builder.build(conversation_id, "carry on")

        assert built.maintenance.attempted
        assert built.maintenance.succeeded
        assert built.maintenance.requests == 1

    async def test_a_failed_checkpoint_still_produces_context(
        self, factory, conversation_id, failing_summariser, maintenance_settings
    ) -> None:
        """The turn must survive a summariser outage."""
        await _talk(conversation_id, factory, _filler(20))
        maintenance = ConversationMaintenanceService(
            factory, summariser=failing_summariser, settings=maintenance_settings
        )
        builder = ConversationContextBuilder(
            factory, maintenance=maintenance, settings=maintenance_settings
        )

        built = await builder.build(conversation_id, "carry on")

        assert built.maintenance.failed
        assert not built.has_summary
        # Falls back to the recent window, which is exactly Phase 8 behaviour.
        assert built.window is not None
        assert built.after_sequence == 0

    async def test_unused_budget_flows_to_the_recent_window(
        self, factory, conversation_id, maintenance_settings
    ) -> None:
        builder = ConversationContextBuilder(factory, settings=maintenance_settings)

        bare = await builder.build(conversation_id, "hi")
        loaded = await builder.build(
            conversation_id,
            "hi",
            memory_block="User prefers concise answers. " * 20,
            profile_summary="Name: Test User",
        )

        assert bare.window.max_tokens >= loaded.window.max_tokens

    async def test_the_window_never_exceeds_the_configured_history_budget(
        self, factory, conversation_id, maintenance_settings
    ) -> None:
        """Spending the budget better, not quietly raising it."""
        builder = ConversationContextBuilder(factory, settings=maintenance_settings)
        built = await builder.build(conversation_id, "hi")
        assert built.window.max_tokens <= maintenance_settings.max_history_tokens

    async def test_an_oversized_message_is_refused_not_truncated(
        self, factory, conversation_id, maintenance_settings
    ) -> None:
        """A silently shortened question gets a confident answer to the wrong thing."""
        builder = ConversationContextBuilder(factory, settings=maintenance_settings)
        enormous = "word " * (maintenance_settings.max_model_context_estimate * 2)

        with pytest.raises(MessageTooLargeError):
            await builder.build(conversation_id, enormous)

    async def test_a_summary_from_an_older_schema_is_ignored(
        self, factory, conversation_id, fake_summariser, maintenance_settings
    ) -> None:
        """Half-interpreting an old payload is worse than not reading it."""
        await _talk(conversation_id, factory, _filler(20))
        maintenance = ConversationMaintenanceService(
            factory, summariser=fake_summariser, settings=maintenance_settings
        )
        await maintenance.maintain(conversation_id)

        import sqlalchemy as sa

        from app.database.models import ConversationSummary as Row

        async with factory() as session:
            await session.execute(
                sa.update(Row)
                .where(Row.conversation_id == conversation_id)
                .values(schema_version=99)
            )
            await session.commit()

        builder = ConversationContextBuilder(
            factory,
            maintenance=ConversationMaintenanceService(
                factory, summariser=None, settings=maintenance_settings
            ),
            settings=maintenance_settings,
        )
        built = await builder.build(conversation_id, "where were we?")

        assert not built.has_summary
        assert built.after_sequence == 0

    async def test_facts_reach_the_context(
        self, factory, conversation_id, maintenance_settings
    ) -> None:
        async with factory() as session:
            await ConversationFactRepository(session).record(
                conversation_id,
                [NewFact(content="The property ID is 35658.", kind="identifier")],
                limit=40,
            )
            await session.commit()

        builder = ConversationContextBuilder(
            factory,
            maintenance=ConversationMaintenanceService(
                factory, summariser=None, settings=maintenance_settings
            ),
            settings=maintenance_settings,
        )
        built = await builder.build(conversation_id, "what is the property id?")

        assert "35658" in built.facts_block
        assert built.facts_used == 1

    async def test_estimated_context_stays_under_the_ceiling(
        self, factory, conversation_id, fake_summariser, maintenance_settings
    ) -> None:
        """The hard ceiling: never knowingly send more than the safe budget."""
        await _talk(conversation_id, factory, _filler(40))
        maintenance = ConversationMaintenanceService(
            factory, summariser=fake_summariser, settings=maintenance_settings
        )
        builder = ConversationContextBuilder(
            factory, maintenance=maintenance, settings=maintenance_settings
        )

        built = await builder.build(conversation_id, "word " * 50)

        assert built.estimated_context_tokens <= (
            maintenance_settings.max_model_context_estimate
        )
