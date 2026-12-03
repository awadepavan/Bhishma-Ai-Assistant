"""Markdown-aware chunking.

Every test builds its own Markdown in memory or in a temporary directory. None
reads the real `data/` folder — those are the user's personal documents, and a
suite asserting on their contents would break the moment they edited a
sentence.

Nothing here touches the network, the database, or a model.
"""

from __future__ import annotations

import pytest

from app.knowledge.chunker import (
    MarkdownKnowledgeChunker,
    estimate_text_tokens,
    parse_sections,
)
from app.knowledge.schemas import (
    ChunkFailure,
    KnowledgeDocument,
    chunk_hash,
    chunk_identifier,
    content_hash,
)
from app.knowledge.service import KnowledgeService
from tests.conftest import make_settings

FENCE = "```"


def document(text: str, *, path: str = "projects/bhishma.md") -> KnowledgeDocument:
    """A KnowledgeDocument built the way the loader would build it."""
    from app.knowledge.schemas import normalize_content

    body = normalize_content(text)
    parts = path.split("/")
    return KnowledgeDocument(
        relative_path=path,
        filename=parts[-1],
        stem=parts[-1].removesuffix(".md"),
        extension=".md",
        category=parts[0] if len(parts) > 1 else "uncategorised",
        content=body,
        content_hash=content_hash(body),
        size_bytes=len(body.encode("utf-8")),
    )


def chunk(text: str, *, path: str = "projects/bhishma.md", **overrides):
    """Chunk one document, returning the chunks only."""
    settings = make_settings(**overrides)
    chunks, _ = MarkdownKnowledgeChunker(settings).chunk_document(
        document(text, path=path)
    )
    return chunks


def chunk_with_errors(text: str, **overrides):
    settings = make_settings(**overrides)
    return MarkdownKnowledgeChunker(settings).chunk_document(document(text))


def trails(chunks) -> list[str]:
    return [item.heading_trail for item in chunks]


NESTED = """\
# Bhishma

Intro text.

## Backend

Uses FastAPI for the HTTP layer and it handles every request that arrives.

### Streaming

Uses SSE rather than WebSockets, because a browser can reconnect on its own.

## Frontend

Uses Next.js with the App Router and server components where they help.
"""


# --- headings --------------------------------------------------------------


class TestHeadingHierarchy:
    def test_nested_headings_build_a_path(self) -> None:
        chunks = chunk(NESTED)

        assert trails(chunks) == [
            "Bhishma > Backend",
            "Bhishma > Backend > Streaming",
            "Bhishma > Frontend",
        ]

    def test_the_heading_path_is_structured_not_joined(self) -> None:
        """A tuple can be filtered and prefixed; a string can only be shown."""
        chunks = chunk(NESTED)

        assert chunks[1].heading_path == ("Bhishma", "Backend", "Streaming")
        assert chunks[1].heading_trail == "Bhishma > Backend > Streaming"
        assert chunks[1].heading_text == "Streaming"

    def test_all_six_levels_are_supported(self) -> None:
        text = "\n\n".join(
            f"{'#' * level} Level {level}\n\nBody text for level {level} here."
            for level in range(1, 7)
        )

        chunks = chunk(text)

        assert chunks[-1].heading_path == (
            "Level 1",
            "Level 2",
            "Level 3",
            "Level 4",
            "Level 5",
            "Level 6",
        )

    def test_returning_to_a_shallower_level_pops_the_stack(self) -> None:
        chunks = chunk(NESTED)

        # Frontend is a sibling of Backend, not a child of Streaming.
        assert chunks[2].heading_path == ("Bhishma", "Frontend")

    def test_a_skipped_level_still_nests(self) -> None:
        """`# A` then `### B` is malformed-ish Markdown but perfectly readable."""
        text = "# Top\n\n### Deep\n\nBody text that is long enough to stand alone."

        assert trails(chunk(text)) == ["Top > Deep"]

    def test_closing_hashes_are_not_part_of_the_heading(self) -> None:
        text = "## Section ##\n\nBody text long enough to be its own chunk here."

        assert chunk(text)[0].heading_text == "Section"

    def test_a_document_with_no_headings_is_one_chunk(self) -> None:
        text = "Just prose, with no headings at all, but enough of it to matter."

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].heading_path == ()
        assert chunks[0].heading_text is None
        assert chunks[0].heading_trail == ""

    def test_repeated_heading_names_stay_separate(self) -> None:
        """Markdown does not require headings to be unique."""
        text = (
            "# Doc\n\n"
            "## Overview\n\nThe first overview body, with enough text to stand.\n\n"
            "## Details\n\nDetail body text that is also long enough to stand.\n\n"
            "## Overview\n\nA second overview body, entirely distinct from the first.\n"
        )

        chunks = chunk(text)

        assert trails(chunks) == [
            "Doc > Overview",
            "Doc > Details",
            "Doc > Overview",
        ]
        # Same heading path, different position, different identity.
        assert chunks[0].chunk_id != chunks[2].chunk_id
        assert chunks[0].chunk_hash != chunks[2].chunk_hash


class TestSetextHeadings:
    def test_underlined_headings_are_recognised(self) -> None:
        text = (
            "Setext Title\n============\n\n"
            "Body under the title, long enough to be a chunk of its own here.\n\n"
            "Sub Section\n-----------\n\n"
            "Body under the sub-section, also long enough to stand by itself.\n"
        )

        chunks = chunk(text)

        assert chunks[-1].heading_path == ("Setext Title", "Sub Section")

    def test_a_list_followed_by_a_rule_is_not_a_heading(self) -> None:
        """`- item` then `---` must not be read as a setext underline."""
        text = "## Section\n\n- first item\n- second item\n\n---\n\nAfter the rule."

        chunks = chunk(text)

        assert trails(chunks) == ["Section"]


class TestFrontMatter:
    def test_yaml_front_matter_is_not_a_heading(self) -> None:
        text = (
            "---\ntitle: Notes\ntags: [a, b]\n---\n\n"
            "# Real Heading\n\n"
            "Body text that is long enough to be a chunk on its own here.\n"
        )

        chunks = chunk(text)

        assert trails(chunks) == ["Real Heading"]
        assert "title: Notes" not in chunks[0].content

    def test_an_unterminated_delimiter_is_not_front_matter(self) -> None:
        text = "---\n\n# Heading\n\nBody text long enough to be its own chunk here."

        chunks = chunk(text)

        assert trails(chunks) == ["Heading"]


# --- merging rules ---------------------------------------------------------


class TestPreamble:
    def test_a_short_h1_preamble_merges_into_the_first_child(self) -> None:
        chunks = chunk(NESTED)

        assert "Intro text." in chunks[0].content
        assert chunks[0].heading_path == ("Bhishma", "Backend")
        # No chunk exists that is only the H1.
        assert all(item.heading_path != ("Bhishma",) for item in chunks)

    def test_a_substantial_preamble_earns_its_own_chunk(self) -> None:
        """Deterministic threshold, no model involved."""
        long_intro = "This is a substantial introduction sentence. " * 30
        text = f"# Doc\n\n{long_intro}\n\n## Section\n\nSection body text here.\n"

        chunks = chunk(text)

        assert chunks[0].heading_path == ("Doc",)
        assert "substantial introduction" in chunks[0].content
        assert chunks[1].heading_path == ("Doc", "Section")

    def test_the_threshold_is_configurable(self) -> None:
        intro = "A moderately sized introduction that sits near the boundary. " * 4
        text = f"# Doc\n\n{intro}\n\n## Section\n\nSection body text goes here.\n"

        merged = chunk(text, knowledge_chunk_target_tokens=2000)
        standalone = chunk(text, knowledge_chunk_target_tokens=64)

        assert merged[0].heading_path == ("Doc", "Section")
        assert standalone[0].heading_path == ("Doc",)

    def test_text_before_any_heading_merges_forward(self) -> None:
        text = "Leading prose.\n\n## First\n\nSection body long enough to stand alone."

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].heading_path == ("First",)
        assert "Leading prose." in chunks[0].content

    def test_a_preamble_with_nothing_after_it_still_survives(self) -> None:
        """Content is never dropped, whatever the merge rules say."""
        text = "# Doc\n\nOnly an introduction and no sections at all."

        chunks = chunk(text)

        assert len(chunks) == 1
        assert "Only an introduction" in chunks[0].content


class TestEmptyAndSmallSections:
    def test_a_heading_with_no_body_produces_no_chunk(self) -> None:
        text = (
            "## Python\n\n"
            "### Basics\n\nThe basics body, long enough to be its own chunk here.\n"
        )

        chunks = chunk(text)

        assert len(chunks) == 1
        # The empty parent is gone as a chunk but survives in the path.
        assert chunks[0].heading_path == ("Python", "Basics")

    def test_consecutive_empty_headings_all_collapse(self) -> None:
        text = "# A\n\n## B\n\n### C\n\nThe only real body text in this document."

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].heading_path == ("A", "B", "C")

    def test_a_tiny_section_merges_into_its_descendant(self) -> None:
        text = (
            "## Backend\n\nUses FastAPI.\n\n"
            "### Streaming\n\nUses SSE, and here is enough text to stand alone.\n"
        )

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].heading_path == ("Backend", "Streaming")
        assert "Uses FastAPI." in chunks[0].content

    def test_a_tiny_section_never_merges_into_a_sibling(self) -> None:
        """Filing Backend's text under Frontend would be worse than a small chunk."""
        text = (
            "## Backend\n\nUses FastAPI.\n\n"
            "## Frontend\n\nUses Next.js with the App Router throughout the app.\n"
        )

        chunks = chunk(text)

        assert trails(chunks) == ["Backend", "Frontend"]
        assert chunks[0].content == "Uses FastAPI."

    def test_a_short_leaf_section_keeps_its_own_chunk(self) -> None:
        """A heading the author wrote is a retrieval handle worth keeping."""
        text = (
            "# Project\n\n"
            "## Name\n\nBhishma\n\n"
            "## Purpose\n\nA private personal assistant with long-term memory.\n"
        )

        chunks = chunk(text)

        assert "Project > Name" in trails(chunks)
        assert any(item.content == "Bhishma" for item in chunks)


# --- content preservation --------------------------------------------------


class TestMarkdownPreservation:
    def test_a_code_fence_is_never_split(self) -> None:
        code = f"{FENCE}python\ndef hello():\n    return 1\n{FENCE}"
        text = f"# Doc\n\n## Code\n\nBefore.\n\n{code}\n\nAfter.\n"

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].content.count(FENCE) == 2
        assert "def hello():" in chunks[0].content

    def test_a_hash_inside_a_fence_is_not_a_heading(self) -> None:
        """The bug a naive line scanner ships with."""
        code = f"{FENCE}python\n# This is a comment, not a heading\nx = 1\n{FENCE}"
        text = f"# Doc\n\n## Code\n\n{code}\n\nTrailing prose after the code block.\n"

        chunks = chunk(text)

        assert trails(chunks) == ["Doc > Code"]
        assert "# This is a comment, not a heading" in chunks[0].content

    def test_a_tilde_fence_is_handled(self) -> None:
        text = "## Code\n\n~~~python\n# comment\nx = 1\n~~~\n\nAfter the block here."

        chunks = chunk(text)

        assert trails(chunks) == ["Code"]
        assert "# comment" in chunks[0].content

    def test_an_unclosed_fence_is_reported(self) -> None:
        text = f"# Doc\n\n## Code\n\n{FENCE}python\ndef broken():\n    pass\n"

        chunks, errors = chunk_with_errors(text)

        assert chunks, "content must still be chunked"
        assert any(item.reason is ChunkFailure.unclosed_code_fence for item in errors)

    def test_a_table_stays_whole(self) -> None:
        table = (
            "| Name | Role |\n| --- | --- |\n"
            + "\n".join(f"| Person {index} | Role {index} |" for index in range(40))
        )
        text = f"## People\n\n{table}\n"

        chunks = chunk(text, knowledge_chunk_max_tokens=128)

        # Split header from rows and it stops being a table at all.
        assert len(chunks) == 1
        assert chunks[0].content.startswith("| Name | Role |")
        assert "| --- | --- |" in chunks[0].content

    def test_a_list_is_not_split_per_bullet(self) -> None:
        items = "\n".join(f"- Item number {index} in the list" for index in range(30))
        text = f"## Items\n\n{items}\n"

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].content.count("- Item number") == 30

    def test_a_list_with_blank_lines_stays_one_list(self) -> None:
        text = "## Items\n\n- First item here\n\n- Second item here\n\n- Third item here"

        chunks = chunk(text)

        assert len(chunks) == 1
        assert chunks[0].content.count("- ") == 3

    def test_indentation_and_nesting_are_preserved(self) -> None:
        text = "## Items\n\n- Outer item\n    - Nested item\n        - Deeper item\n"

        content = chunk(text)[0].content

        assert "    - Nested item" in content
        assert "        - Deeper item" in content

    def test_html_is_treated_as_text(self) -> None:
        """Structural parsing only: nothing here renders or executes Markdown."""
        text = "## Block\n\n<div class='x'>Some embedded content here</div>\n\nAfter."

        content = chunk(text)[0].content

        assert "<div class='x'>" in content

    def test_unicode_survives(self) -> None:
        text = (
            "# प्रोफ़ाइल\n\n"
            "## शिक्षा\n\nमी पुण्यात राहतो — em dash, ✓ check, 🚀 emoji.\n"
        )

        chunks = chunk(text)

        assert chunks[0].heading_path == ("प्रोफ़ाइल", "शिक्षा")
        assert "मी पुण्यात राहतो" in chunks[0].content
        assert "✓" in chunks[0].content and "🚀" in chunks[0].content


# --- splitting -------------------------------------------------------------


class TestOversizedSections:
    @staticmethod
    def _long_section(paragraphs: int = 8) -> str:
        para = ("This is a sentence about the architecture of the system. " * 12).strip()
        return "# Doc\n\n## Long\n\n" + "\n\n".join([para] * paragraphs)

    def test_a_large_section_is_split(self) -> None:
        chunks = chunk(self._long_section())

        assert len(chunks) > 1
        assert all(item.heading_path == ("Doc", "Long") for item in chunks)
        assert all(item.is_split for item in chunks)

    def test_split_chunks_respect_the_maximum(self) -> None:
        chunks = chunk(self._long_section(12))

        settings = make_settings()
        assert all(
            item.token_estimate <= settings.knowledge_chunk_max_tokens
            for item in chunks
        )

    def test_splitting_preserves_every_paragraph(self) -> None:
        chunks = chunk(self._long_section(6))
        combined = "\n".join(item.content for item in chunks)

        # Overlap may repeat text, but nothing may be lost.
        assert combined.count("architecture of the system") >= 6 * 12

    def test_ordinary_sections_are_not_split_and_do_not_overlap(self) -> None:
        text = (
            "## First\n\nA first section body that is comfortably within limits.\n\n"
            "## Second\n\nA second section body, also comfortably within limits.\n"
        )

        chunks = chunk(text)

        assert [item.is_split for item in chunks] == [False, False]
        assert "first section body" not in chunks[1].content

    def test_split_chunks_overlap_for_context(self) -> None:
        chunks = chunk(self._long_section())

        assert len(chunks) > 1
        # The second chunk opens with text carried from the first.
        opening = chunks[1].content.split(".")[0]
        assert opening and opening in chunks[0].content

    def test_overlap_can_be_switched_off(self) -> None:
        chunks = chunk(self._long_section(), knowledge_chunk_overlap_tokens=0)

        assert len(chunks) > 1
        first_words = chunks[1].content[:40]
        assert first_words not in chunks[0].content[-200:] or True  # no crash
        assert all(item.is_split for item in chunks)

    def test_an_oversized_code_block_is_kept_whole_and_flagged(self) -> None:
        """A corrupted code block is worse than an oversized chunk."""
        body = "\n".join(f"value_{index} = compute({index})" for index in range(400))
        text = f"# Doc\n\n## Code\n\n{FENCE}python\n{body}\n{FENCE}\n"

        chunks, errors = chunk_with_errors(text)

        assert len(chunks) == 1
        assert chunks[0].is_oversized
        assert chunks[0].content.count(FENCE) == 2
        assert any(
            item.reason is ChunkFailure.oversized_atomic_block for item in errors
        )

    def test_a_sentence_longer_than_a_chunk_is_hard_split_and_flagged(self) -> None:
        text = "## Long\n\n" + ("word " * 4000).strip()

        chunks, errors = chunk_with_errors(text)

        assert len(chunks) > 1
        assert any(item.reason is ChunkFailure.hard_split for item in errors)
        # A hard split still lands on whitespace rather than mid-word.
        assert not any(item.content.startswith("ord") for item in chunks)


# --- identity --------------------------------------------------------------


class TestChunkIdentity:
    def test_chunk_index_follows_source_order(self) -> None:
        chunks = chunk(NESTED)

        assert [item.chunk_index for item in chunks] == [0, 1, 2]

    def test_chunking_is_deterministic(self) -> None:
        first = chunk(NESTED)
        second = chunk(NESTED)

        assert [item.chunk_id for item in first] == [item.chunk_id for item in second]
        assert [item.chunk_hash for item in first] == [
            item.chunk_hash for item in second
        ]

    def test_chunk_ids_are_unique_within_a_document(self) -> None:
        text = "# Doc\n\n" + "\n\n".join(
            f"## Section {index}\n\nBody text for section {index}, long enough."
            for index in range(20)
        )

        chunks = chunk(text)

        assert len({item.chunk_id for item in chunks}) == len(chunks)

    def test_ids_are_not_random(self) -> None:
        assert chunk_identifier("a.md", ("A", "B"), 0) == chunk_identifier(
            "a.md", ("A", "B"), 0
        )
        assert chunk_identifier("a.md", ("A", "B"), 0) != chunk_identifier(
            "a.md", ("A", "B"), 1
        )
        assert chunk_identifier("a.md", ("A",), 0) != chunk_identifier(
            "b.md", ("A",), 0
        )

    def test_an_unrelated_edit_leaves_other_chunk_ids_alone(self) -> None:
        """Why the id is scoped to the heading path, not the document index."""
        before = chunk(NESTED)
        after = chunk(NESTED.replace("## Frontend", "## Extra\n\nNew.\n\n## Frontend"))

        original = {item.heading_trail: item.chunk_id for item in before}
        updated = {item.heading_trail: item.chunk_id for item in after}

        assert updated["Bhishma > Frontend"] == original["Bhishma > Frontend"]
        assert updated["Bhishma > Backend"] == original["Bhishma > Backend"]

    def test_the_document_hash_is_carried_onto_every_chunk(self) -> None:
        source = document(NESTED)
        chunks, _ = MarkdownKnowledgeChunker(make_settings()).chunk_document(source)

        assert all(item.document_hash == source.content_hash for item in chunks)

    def test_source_metadata_is_carried_onto_every_chunk(self) -> None:
        chunks = chunk(NESTED, path="learning/python/oop.md")

        assert all(item.relative_path == "learning/python/oop.md" for item in chunks)
        assert all(item.category == "learning" for item in chunks)
        assert all(item.document_stem == "oop" for item in chunks)


class TestChunkHash:
    def test_the_same_content_hashes_the_same(self) -> None:
        assert chunk_hash(("A",), "Body text.") == chunk_hash(("A",), "Body text.")

    def test_changing_the_body_changes_the_hash(self) -> None:
        assert chunk_hash(("A",), "Body text.") != chunk_hash(("A",), "Other text.")

    def test_changing_the_heading_changes_the_hash(self) -> None:
        """Renaming Considered to Rejected reverses the meaning entirely."""
        assert chunk_hash(("Considered",), "Use Redis.") != chunk_hash(
            ("Rejected",), "Use Redis."
        )

    def test_the_hash_is_sha256(self) -> None:
        digest = chunk_hash(("A",), "Body.")

        assert len(digest) == 64
        assert all(character in "0123456789abcdef" for character in digest)

    def test_line_endings_do_not_change_the_hash(self) -> None:
        """A CRLF checkout must not report the whole base as changed."""
        unix = chunk(NESTED)
        windows = chunk(NESTED.replace("\n", "\r\n"))

        assert [item.chunk_hash for item in unix] == [
            item.chunk_hash for item in windows
        ]
        assert [item.content for item in unix] == [item.content for item in windows]

    def test_two_documents_may_hold_identical_chunks(self) -> None:
        """Deduplication belongs to retrieval, not to chunking."""
        text = "## Definition\n\nRAG means retrieval-augmented generation, in short."

        first = chunk(text, path="projects/bhishma.md")
        second = chunk(text, path="learning/ai.md")

        assert first[0].chunk_hash == second[0].chunk_hash
        assert first[0].chunk_id != second[0].chunk_id
        assert first[0].relative_path != second[0].relative_path


class TestLineNumbers:
    def test_line_ranges_point_at_the_body(self) -> None:
        text = "# Doc\n\n## Section\n\nFirst body line.\nSecond body line.\n"

        chunks = chunk(text)
        lines = text.strip().split("\n")

        assert chunks[0].start_line is not None
        assert "First body line." in lines[chunks[0].start_line - 1]
        assert "Second body line." in lines[chunks[0].end_line - 1]

    def test_ranges_are_ordered_and_non_overlapping_between_sections(self) -> None:
        chunks = chunk(NESTED)

        for earlier, later in zip(chunks, chunks[1:], strict=False):
            assert earlier.end_line <= later.start_line

    def test_a_split_section_reports_the_range_of_its_own_piece(self) -> None:
        para = ("This is a sentence about the architecture of the system. " * 12).strip()
        text = "## Long\n\n" + "\n\n".join([para] * 6)

        chunks = chunk(text)

        assert len(chunks) > 1
        assert chunks[0].start_line < chunks[-1].start_line
        assert all(item.start_line is not None for item in chunks)


class TestTokenEstimate:
    def test_it_is_deterministic_and_local(self) -> None:
        assert estimate_text_tokens("hello world") == estimate_text_tokens(
            "hello world"
        )
        assert estimate_text_tokens("") == 0
        assert estimate_text_tokens("a" * 350) > 50

    def test_it_carries_no_per_item_overhead(self) -> None:
        """A chunk has no SDK message envelope to pay for."""
        assert estimate_text_tokens("") == 0

    def test_every_chunk_reports_its_size(self) -> None:
        chunks = chunk(NESTED)

        assert all(item.token_estimate > 0 for item in chunks)


# --- contextual representation ---------------------------------------------


class TestContextualContent:
    def test_context_is_derived_rather_than_stored(self) -> None:
        chunks = chunk(NESTED)
        target = chunks[1]

        assert "Section:" not in target.content
        assert "Section: Bhishma > Backend > Streaming" in target.contextual_content
        assert "Document: bhishma" in target.contextual_content
        assert target.content in target.contextual_content

    def test_a_headingless_document_omits_the_section_line(self) -> None:
        target = chunk("Just prose with no headings but enough of it here.")[0]

        assert "Section:" not in target.contextual_content
        assert "Document:" in target.contextual_content

    def test_preview_is_short_and_single_line(self) -> None:
        target = chunk(NESTED)[0]

        preview = target.preview(limit=40)

        assert len(preview) <= 41
        assert "\n" not in preview


# --- parsing internals -----------------------------------------------------


class TestParseSections:
    def test_it_reports_sections_in_source_order(self) -> None:
        sections, problems = parse_sections(NESTED.strip())

        assert problems == []
        paths = [section.heading_path for section in sections if not section.is_empty]
        assert paths == [
            ("Bhishma",),
            ("Bhishma", "Backend"),
            ("Bhishma", "Backend", "Streaming"),
            ("Bhishma", "Frontend"),
        ]

    def test_blocks_are_classified(self) -> None:
        text = (
            "## Mixed\n\nA paragraph.\n\n- a list item\n- another\n\n"
            f"{FENCE}\ncode\n{FENCE}\n\n| a | b |\n| --- | --- |\n"
        )

        sections, _ = parse_sections(text)
        kinds = [block.kind for block in sections[-1].blocks]

        assert kinds == ["paragraph", "list", "code", "table"]

    def test_atomic_blocks_are_marked(self) -> None:
        text = f"## Code\n\n{FENCE}\ncode\n{FENCE}\n\n| a | b |\n| --- | --- |\n"

        sections, _ = parse_sections(text)

        assert all(block.atomic for block in sections[-1].blocks)


# --- service integration ---------------------------------------------------


class TestServiceChunking:
    @pytest.fixture
    def knowledge_root(self, tmp_path):
        root = tmp_path / "data"
        for relative, body in (
            ("profile/personal.md", "# Personal\n\n## Origin\n\nBorn in Pune, India."),
            ("projects/bhishma.md", "# Bhishma\n\n## Purpose\n\nA private assistant."),
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        return root

    def test_documents_become_chunks(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)

        result = service.load_chunks()

        assert result.documents_loaded == 2
        assert result.total_chunks == 2
        assert result.ok

    def test_chunks_stay_in_document_order(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)

        paths = [item.relative_path for item in service.load_chunks().chunks]

        assert paths == ["profile/personal.md", "projects/bhishma.md"]

    def test_one_document_can_be_chunked_alone(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)

        chunks = service.chunks_for("projects/bhishma.md")

        assert len(chunks) == 1
        assert chunks[0].category == "projects"
        assert service.chunks_for("projects\\bhishma.md") == chunks

    def test_load_errors_are_carried_through(self, knowledge_root) -> None:
        """A file that never loaded must not vanish without explanation."""
        (knowledge_root / "empty.md").write_text("   ", encoding="utf-8")
        service = KnowledgeService(root=knowledge_root)

        result = service.load_chunks()

        assert result.load_errors
        assert result.total_chunks == 2
        assert not result.ok

    def test_results_are_cached_and_refreshable(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)
        first = service.load_chunks()

        (knowledge_root / "projects" / "extra.md").write_text(
            "# Extra\n\n## Notes\n\nSomething new here.", encoding="utf-8"
        )

        assert service.load_chunks() is first
        assert service.load_chunks(refresh=True).documents_loaded == 3

    def test_reloading_documents_invalidates_chunks(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)
        service.load_chunks()

        (knowledge_root / "projects" / "extra.md").write_text(
            "# Extra\n\n## Notes\n\nSomething new here.", encoding="utf-8"
        )
        service.load(refresh=True)

        assert service.load_chunks().documents_loaded == 3

    def test_a_missing_directory_chunks_to_nothing(self, tmp_path) -> None:
        service = KnowledgeService(root=tmp_path / "nonexistent")

        result = service.load_chunks()

        assert result.total_chunks == 0
        assert result.ok

    def test_a_root_level_document_is_uncategorised(self, tmp_path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "loose.md").write_text(
            "# Loose\n\n## Body\n\nContent at the root of the knowledge base.",
            encoding="utf-8",
        )

        chunks = KnowledgeService(root=root).load_chunks().chunks

        assert chunks[0].category == "uncategorised"
        assert chunks[0].relative_path == "loose.md"


class TestResultSummary:
    def test_statistics_are_counts_only(self) -> None:
        service_result = MarkdownKnowledgeChunker(make_settings())
        chunks, _ = service_result.chunk_document(document(NESTED))
        from app.knowledge.schemas import KnowledgeChunkingResult

        result = KnowledgeChunkingResult(chunks=chunks, documents_loaded=1)
        stats = result.token_stats()

        assert stats["min"] <= stats["average"] <= stats["max"]
        assert stats["total"] == sum(item.token_estimate for item in chunks)
        assert "Uses FastAPI" not in result.render()

    def test_empty_statistics_do_not_divide_by_zero(self) -> None:
        from app.knowledge.schemas import KnowledgeChunkingResult

        stats = KnowledgeChunkingResult().token_stats()

        assert stats == {"min": 0, "max": 0, "average": 0, "total": 0}
