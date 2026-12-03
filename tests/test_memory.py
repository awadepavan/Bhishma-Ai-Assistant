"""Long-term memory: storage, deduplication, conflicts, retrieval, profile.

Every test here is deterministic and makes zero Gemini requests — which is the
point: explicit memory must never depend on a model call.
"""

from __future__ import annotations

import uuid

import pytest

from app.memory.normalization import (
    normalize,
    shares_grounding,
    similarity,
    suggests_addition,
    suggests_replacement,
)
from app.memory.schemas import (
    MemoryAction,
    MemoryCandidate,
    MemoryCategory,
    MemorySource,
    MemoryStatus,
)
from app.memory.service import MemoryService, ProfileService


def candidate(content: str, category=MemoryCategory.preference, **kwargs) -> MemoryCandidate:
    return MemoryCandidate(content=content, category=category, **kwargs)


@pytest.fixture
def memories(factory) -> MemoryService:
    return MemoryService(factory)


@pytest.fixture
def profile(factory) -> ProfileService:
    return ProfileService(factory)


class TestExplicitMemory:
    async def test_remember_stores_a_fact(self, memories):
        decision = await memories.remember(candidate("User prefers Python"))

        assert decision.action is MemoryAction.add
        stored = await memories.list()
        assert [m.content for m in stored] == ["User prefers Python"]

    async def test_explicit_memories_get_high_confidence(self, memories):
        await memories.remember(
            candidate("User prefers Python", source=MemorySource.explicit_user)
        )
        stored = (await memories.list())[0]
        assert stored.confidence >= 0.9

    async def test_automatic_extraction_is_less_confident(self, memories):
        await memories.remember(
            candidate(
                "User prefers Python",
                source=MemorySource.automatic_extraction,
            ),
            grounding_message="I have been using Python a lot",
        )
        stored = (await memories.list())[0]
        assert stored.confidence < 0.9

    async def test_importance_defaults_by_category(self, memories):
        await memories.remember(candidate("User works as an AI engineer", MemoryCategory.career))
        await memories.remember(candidate("User enjoys chess", MemoryCategory.interest))

        by_content = {m.content: m.importance for m in await memories.list()}
        # Career outranks a casual interest without asking a model to score it.
        assert by_content["User works as an AI engineer"] > by_content["User enjoys chess"]

    async def test_get_by_id(self, memories):
        decision = await memories.remember(candidate("User prefers Python"))
        fetched = await memories.get(decision.memory_id)
        assert fetched.content == "User prefers Python"

    async def test_empty_content_is_rejected(self, memories):
        from pydantic import ValidationError

        # Blocked by the schema before it ever reaches the database.
        with pytest.raises(ValidationError):
            await memories.remember(candidate("  "))


class TestForget:
    async def test_forget_deactivates_without_deleting(self, memories):
        decision = await memories.remember(candidate("User prefers Java"))

        assert await memories.forget(decision.memory_id) is True

        assert await memories.list() == []
        inactive = await memories.list(status=MemoryStatus.inactive)
        assert [m.content for m in inactive] == ["User prefers Java"]

    async def test_forgotten_memories_are_not_retrieved(self, memories):
        decision = await memories.remember(candidate("User prefers Java"))
        await memories.forget(decision.memory_id)

        assert await memories.search("Java") == []

    async def test_hard_delete_removes_the_row(self, memories):
        decision = await memories.remember(candidate("User prefers Java"))

        assert await memories.forget(decision.memory_id, hard=True) is True

        assert await memories.list(status=None) == []

    async def test_forget_by_description(self, memories):
        await memories.remember(candidate("User prefers practical examples"))

        forgotten = await memories.forget_matching("practical examples")

        assert len(forgotten) == 1
        assert await memories.list() == []

    async def test_forgetting_something_unknown_is_harmless(self, memories):
        assert await memories.forget_matching("something never mentioned") == []
        assert await memories.forget(uuid.uuid4()) is False


class TestDeduplication:
    """No model call is spent deciding these."""

    @pytest.mark.parametrize(
        "second",
        [
            "User prefers Python",
            "user prefers python",
            "  User   prefers   Python  ",
            "User prefers Python.",
            "USER PREFERS PYTHON!",
        ],
    )
    async def test_trivial_restatements_do_not_duplicate(self, memories, second):
        await memories.remember(candidate("User prefers Python"))
        decision = await memories.remember(candidate(second))

        assert decision.action is MemoryAction.duplicate
        assert len(await memories.list()) == 1

    async def test_paraphrases_do_not_duplicate(self, memories):
        await memories.remember(candidate("User prefers practical examples"))
        decision = await memories.remember(
            candidate("User likes practical examples")
        )

        assert decision.action is MemoryAction.duplicate
        assert len(await memories.list()) == 1

    async def test_a_more_detailed_restatement_refines_the_original(self, memories):
        await memories.remember(candidate("User prefers Python"))
        await memories.remember(candidate("User prefers Python for backend development"))

        stored = await memories.list()
        assert len(stored) == 1
        assert "backend" in stored[0].content

    async def test_genuinely_different_facts_coexist(self, memories):
        await memories.remember(candidate("User prefers Python"))
        await memories.remember(candidate("User prefers dark mode editors"))

        assert len(await memories.list()) == 2

    async def test_same_text_in_different_categories_is_not_a_duplicate(self, memories):
        await memories.remember(candidate("Bhishma", MemoryCategory.project))
        await memories.remember(candidate("Bhishma", MemoryCategory.goal))

        assert len(await memories.list()) == 2

    async def test_repeating_a_fact_reinforces_it(self, memories):
        await memories.remember(
            candidate("User prefers Python", source=MemorySource.automatic_extraction),
            grounding_message="I prefer Python",
        )
        before = (await memories.list())[0]

        await memories.remember(
            candidate("User prefers Python", source=MemorySource.explicit_user)
        )
        after = (await memories.list())[0]

        assert after.confidence > before.confidence


class TestConflictResolution:
    async def test_a_replacement_supersedes_the_old_fact(self, memories):
        await memories.remember(
            candidate("User works as a web developer", MemoryCategory.career)
        )
        decision = await memories.remember(
            candidate("User now works as an AI engineer instead", MemoryCategory.career)
        )

        assert decision.action is MemoryAction.update
        active = await memories.list()
        assert len(active) == 1
        assert "AI engineer" in active[0].content

        # The old fact is preserved as history, not deleted.
        superseded = await memories.list(status=MemoryStatus.superseded)
        assert "web developer" in superseded[0].content

    async def test_an_addition_does_not_replace(self, memories):
        await memories.remember(candidate("User works on Project A", MemoryCategory.project))
        decision = await memories.remember(
            candidate("User is also working on Project B", MemoryCategory.project)
        )

        assert decision.action is MemoryAction.add
        assert len(await memories.list()) == 2

    async def test_new_skills_never_invalidate_old_skills(self, memories):
        """Skills accumulate; only current-state categories get replaced."""
        await memories.remember(candidate("User knows Python", MemoryCategory.technical_skill))
        await memories.remember(
            candidate("User now knows Rust", MemoryCategory.technical_skill)
        )

        assert len(await memories.list()) == 2

    async def test_explicit_replacement_target_is_honoured(self, memories):
        first = await memories.remember(candidate("User prefers Java"))

        decision = await memories.remember(
            candidate("User prefers Python", replaces_memory_id=first.memory_id)
        )

        assert decision.action is MemoryAction.update
        assert decision.superseded_memory_id == first.memory_id
        active = await memories.list()
        assert [m.content for m in active] == ["User prefers Python"]

    async def test_superseded_memories_are_not_retrieved(self, memories):
        await memories.remember(
            candidate("User works as a web developer", MemoryCategory.career)
        )
        await memories.remember(
            candidate("User now works as an AI engineer instead", MemoryCategory.career)
        )

        results = await memories.search("what is the user's job")
        assert all("web developer" not in m.content for m in results)


class TestSafetyRules:
    async def test_tool_json_never_becomes_a_memory(self, memories):
        decision = await memories.remember(
            candidate('{"query": "current project", "category": "project"}')
        )
        assert decision.action is MemoryAction.ignore
        assert await memories.list() == []

    async def test_ungrounded_automatic_memories_are_rejected(self, memories):
        """The feedback-loop guard.

        Bhishma suggesting "you might prefer React" must not become a fact
        about the user just because Bhishma said it.
        """
        decision = await memories.remember(
            candidate(
                "User prefers React for frontend work",
                source=MemorySource.automatic_extraction,
            ),
            grounding_message="What should I use to build a website?",
        )

        assert decision.action is MemoryAction.ignore
        assert await memories.list() == []

    async def test_grounded_automatic_memories_are_accepted(self, memories):
        decision = await memories.remember(
            candidate(
                "User is learning FastAPI",
                MemoryCategory.learning,
                source=MemorySource.automatic_extraction,
            ),
            grounding_message="I have started learning FastAPI this week",
        )

        assert decision.action is MemoryAction.add

    async def test_explicit_memories_skip_the_grounding_check(self, memories):
        """When the user says "remember X", X is what they said."""
        decision = await memories.remember(
            candidate("User prefers concise answers", source=MemorySource.explicit_user),
            grounding_message="remember that",
        )
        assert decision.action is MemoryAction.add


class TestRetrieval:
    async def test_relevant_memories_rank_above_irrelevant_ones(self, memories):
        await memories.remember(candidate("User is learning FastAPI", MemoryCategory.learning))
        await memories.remember(candidate("User enjoys hiking", MemoryCategory.interest))

        results = await memories.search("Tell me about FastAPI")

        assert results[0].content == "User is learning FastAPI"

    async def test_category_filter_narrows_results(self, memories):
        await memories.remember(candidate("User is building Bhishma", MemoryCategory.project))
        await memories.remember(candidate("User enjoys hiking", MemoryCategory.interest))

        results = await memories.search("", category=MemoryCategory.project)

        assert [m.content for m in results] == ["User is building Bhishma"]

    async def test_retrieval_is_limited(self, memories):
        for index in range(10):
            await memories.remember(candidate(f"User likes topic number {index}"))

        assert len(await memories.search("topic", limit=3)) <= 3

    async def test_context_block_is_formatted_for_the_prompt(self, memories):
        await memories.remember(candidate("User prefers practical examples"))

        context = await memories.build_context("Explain decorators")

        assert "[preference] User prefers practical examples" in context.block
        # No internal metadata leaks into the prompt.
        assert "confidence" not in context.block
        assert str(context.memories[0].id) not in context.block

    async def test_empty_memory_produces_empty_context(self, memories):
        context = await memories.build_context("anything")
        assert context.is_empty
        assert context.block == ""

    async def test_using_a_memory_records_access(self, memories):
        await memories.remember(candidate("User is learning FastAPI", MemoryCategory.learning))

        await memories.build_context("FastAPI question")

        assert (await memories.list())[0].access_count >= 1


class TestNormalization:
    @pytest.mark.parametrize(
        "left,right",
        [
            ("User prefers Python", "user prefers python."),
            ("User  prefers   Python", "User prefers Python"),
            ("Café", "Cafe"),
        ],
    )
    def test_equivalent_text_normalizes_identically(self, left, right):
        assert normalize(left) == normalize(right)

    def test_similarity_is_high_for_paraphrases(self):
        assert similarity("User prefers practical examples", "User likes practical examples") > 0.7

    def test_similarity_is_low_for_unrelated_facts(self):
        assert similarity("User prefers Python", "User lives in Berlin") < 0.3

    def test_replacement_and_addition_markers(self):
        assert suggests_replacement("I am now working on Project B instead")
        assert not suggests_replacement("I am working on Project B")
        assert suggests_addition("I am also working on Project B")
        # "also" wins over "now": an addition is not a replacement.
        assert not suggests_replacement("I am now also working on Project B")

    def test_grounding_detects_invented_details(self):
        assert shares_grounding("User is learning FastAPI", "I started learning FastAPI")
        assert not shares_grounding(
            "User prefers React for frontend", "What should I use for a website?"
        )


class TestProfile:
    async def test_profile_starts_empty(self, profile):
        assert await profile.get() == {
            "display_name": None,
            "occupation": None,
            "location": None,
        }

    async def test_update_and_read_back(self, profile):
        await profile.update(display_name="Pavan", occupation="AI Engineer")

        stored = await profile.get()
        assert stored["display_name"] == "Pavan"
        assert stored["occupation"] == "AI Engineer"
        assert stored["location"] is None  # never invented

    async def test_a_field_can_be_cleared(self, profile):
        await profile.update(display_name="Pavan")
        await profile.update(display_name=None)

        assert (await profile.get())["display_name"] is None

    async def test_unknown_fields_are_rejected(self, profile):
        with pytest.raises(ValueError):
            await profile.update(favourite_colour="blue")

    async def test_summary_line_omits_unknown_fields(self, profile):
        await profile.update(display_name="Pavan")
        summary = await profile.summary_line()

        assert "Pavan" in summary
        assert "location" not in summary

    async def test_profile_persists_across_service_instances(self, factory):
        await ProfileService(factory).update(occupation="AI Engineer")
        assert (await ProfileService(factory).get())["occupation"] == "AI Engineer"


class TestClearAll:
    async def test_clearing_memory_also_clears_the_profile(self, memories, profile):
        await memories.remember(candidate("User prefers Python"))
        await profile.update(display_name="Pavan")

        removed = await memories.clear_all()

        assert removed == 1
        assert await memories.list(status=None) == []
        assert (await profile.get())["display_name"] is None

    async def test_clearing_memory_does_not_touch_conversations(self, factory, memories):
        """Conversation history and memory are different things."""
        from app.services.conversation_service import ConversationService
        from app.sessions.database_session import DatabaseSession
        from tests.conftest import user_item

        conversations = ConversationService(factory)
        summary = await conversations.create()
        await DatabaseSession(summary.id, session_factory=factory).add_items(
            [user_item("hello")]
        )
        await memories.remember(candidate("User prefers Python"))

        await memories.clear_all()

        assert (await conversations.get(summary.id)).message_count == 1


class TestUserIsolation:
    async def test_memories_are_scoped_per_user(self, factory):
        """Single user today, but the scoping must already work."""
        other_user = uuid.uuid4()
        mine = MemoryService(factory)
        theirs = MemoryService(factory, user_id=other_user)

        await mine.remember(candidate("User prefers Python"))
        await theirs.remember(candidate("User prefers Go"))

        assert [m.content for m in await mine.list()] == ["User prefers Python"]
        assert [m.content for m in await theirs.list()] == ["User prefers Go"]

    async def test_one_user_cannot_read_another_users_memory_by_id(self, factory):
        mine = MemoryService(factory)
        decision = await mine.remember(candidate("User prefers Python"))

        theirs = MemoryService(factory, user_id=uuid.uuid4())
        assert await theirs.get(decision.memory_id) is None
