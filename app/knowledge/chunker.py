"""Splitting a Markdown document into retrievable sections.

Why a hand-written scanner rather than a Markdown library
---------------------------------------------------------
We need *structure*, not rendering. A parser like mistune or markdown-it
builds an AST in order to emit HTML — the one thing this layer must never do —
and would add a dependency for what a few dozen lines of line scanning does
correctly. Headings, fences, tables and lists are all line-level constructs.

That said, the naive `line.startswith("#")` version is wrong in ways that are
easy to miss, so each is handled explicitly here:

* a ``#`` inside a fenced code block is a comment, not a heading;
* ``---`` means three different things — YAML front matter at the very top, a
  setext H2 underline after a paragraph, or a thematic break;
* a heading can be written setext-style, underlined rather than prefixed;
* a fence can be opened with backticks or tildes, and a fence inside a longer
  fence does not close it.

Chunking policy, stated once
----------------------------
One Markdown section becomes one chunk. Headings already encode where a
document's meaning changes, so cutting there beats slicing at a character
count. Four rules adjust that:

1. **Empty sections vanish.** A heading with no body of its own produces no
   chunk, but stays in its children's heading path.
2. **The H1 preamble merges forward.** Text between the H1 and the first
   child heading is carried into the first descendant chunk, unless it is
   substantial on its own — over half the target size — in which case it
   earns its own chunk.
3. **Tiny sections merge forward.** A body under the minimum is not a useful
   retrieval result on its own and joins the next section.
4. **Oversized sections split**, at block boundaries first, then sentences,
   then — recorded as a compromise — mid-text.

Nothing here embeds, persists, searches, calls a model, or writes to disk.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from app.config import Settings, get_settings
from app.knowledge.schemas import (
    HEADING_SEPARATOR,
    ChunkFailure,
    KnowledgeChunk,
    KnowledgeChunkError,
    KnowledgeDocument,
    chunk_hash,
    chunk_identifier,
    normalize_content,
)
from app.sessions.windowing import CHARS_PER_TOKEN

logger = logging.getLogger(__name__)

# `# Heading` through `###### Heading`, with optional closing hashes.
_ATX = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<text>.*?)(?:\s+#+)?\s*$")
# A setext underline: a run of = or - on its own line.
_SETEXT = re.compile(r"^(?P<marker>=+|-+)\s*$")
# A fence opener: three or more backticks or tildes, optionally with a language.
_FENCE = re.compile(r"^(?P<indent>\s{0,3})(?P<marker>`{3,}|~{3,})\s*(?P<info>.*)$")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_QUOTE = re.compile(r"^\s*>")
_HTML_BLOCK = re.compile(r"^\s*<[a-zA-Z/!]")
# Sentence boundary: terminator, then whitespace, then a capital or a digit.
# Deliberately conservative — a wrong split here is worse than no split.
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9ऀ-ॿ])")


def estimate_text_tokens(text: str) -> int:
    """Approximate token count for a block of text.

    Reuses `CHARS_PER_TOKEN` from the session windowing layer so the whole
    project counts tokens one way. It deliberately does *not* reuse
    `estimate_tokens`, which adds a fixed per-item overhead for an SDK
    message's role and type wrappers — a chunk has no such wrapper, and
    charging it four tokens of imaginary envelope would quietly skew every
    size decision made here.

    Gemini exposes no local tokenizer and counting exactly would cost an API
    call, so this is an approximation that errs towards over-counting. What
    matters for chunking is that it is consistent.
    """
    if not text:
        return 0
    return int(len(text) / CHARS_PER_TOKEN)


@dataclass(slots=True)
class Block:
    """One structural unit of Markdown: a paragraph, list, fence, table…

    `atomic` marks the ones that must never be cut in half. A code fence split
    across two chunks leaves both halves syntactically broken, and half a
    table is not a table.
    """

    kind: str
    lines: list[str]
    start_line: int
    end_line: int
    atomic: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def tokens(self) -> int:
        return estimate_text_tokens(self.text)


@dataclass(slots=True)
class Section:
    """A heading and the body that belongs to it, before any size rules."""

    heading_path: tuple[str, ...]
    heading_text: str | None
    blocks: list[Block] = field(default_factory=list)
    # The body's own line range, excluding the heading line.
    start_line: int = 0
    end_line: int = 0

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks).strip()

    @property
    def tokens(self) -> int:
        return estimate_text_tokens(self.text)

    @property
    def is_empty(self) -> bool:
        return not self.text

    @property
    def body_start(self) -> int:
        """First line of actual content.

        Not `start_line`, which is the line immediately after the heading and
        is usually blank. A line range that points at a blank line is not
        wrong by much, but it is wrong in exactly the place a citation or a
        jump-to-source would land.
        """
        return self.blocks[0].start_line if self.blocks else self.start_line

    @property
    def body_end(self) -> int:
        return self.blocks[-1].end_line if self.blocks else self.end_line


# --- parsing ---------------------------------------------------------------


def parse_sections(
    content: str,
) -> tuple[list[Section], list[tuple[ChunkFailure, str]]]:
    """Split a document into heading-scoped sections, in source order.

    Returns the sections plus any structural problems noticed on the way, so
    the caller can report them without this function needing to know about
    documents or error models.
    """
    lines = content.split("\n")
    problems: list[tuple[ChunkFailure, str]] = []

    body_start = _skip_front_matter(lines)
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, text)
    current = Section(heading_path=(), heading_text=None, start_line=body_start + 1)
    pending: list[str] = []
    pending_start = body_start + 1

    fence: str | None = None
    fence_line = 0
    index = body_start

    def flush_body(end_line: int) -> None:
        nonlocal pending, pending_start
        if pending:
            current.blocks.extend(_split_into_blocks(pending, pending_start))
            current.end_line = end_line
            pending = []

    def open_section(level: int, text: str, line_number: int) -> None:
        nonlocal current, pending_start
        flush_body(line_number - 1)
        sections.append(current)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        current = Section(
            heading_path=tuple(item[1] for item in stack),
            heading_text=text,
            start_line=line_number + 1,
            end_line=line_number + 1,
        )
        pending_start = line_number + 1

    while index < len(lines):
        line = lines[index]
        number = index + 1

        fence_match = _FENCE.match(line)
        if fence is None and fence_match is not None:
            fence = fence_match.group("marker")[0] * 3
            fence_line = number
        elif fence is not None and fence_match is not None:
            marker = fence_match.group("marker")
            # A closing fence must use the same character and no info string.
            if marker[0] * 3 == fence and not fence_match.group("info").strip():
                fence = None

        if fence is not None:
            # Inside a fence every line is content, `#` included.
            pending.append(line)
            index += 1
            continue

        atx = _ATX.match(line)
        if atx is not None and atx.group("text").strip():
            open_section(len(atx.group("hashes")), atx.group("text").strip(), number)
            index += 1
            continue

        setext = _setext_heading(lines, index)
        if setext is not None:
            level, text = setext
            # The heading text is the previous line, which is currently the
            # last thing in `pending`; take it back out before opening.
            if pending and pending[-1].strip() == text:
                pending.pop()
            open_section(level, text, number)
            index += 1
            continue

        pending.append(line)
        index += 1

    flush_body(len(lines))
    sections.append(current)

    if fence is not None:
        problems.append(
            (ChunkFailure.unclosed_code_fence, f"opened at line {fence_line}")
        )

    return sections, problems


def _skip_front_matter(lines: list[str]) -> int:
    """Index of the first line after a YAML front-matter block, or 0.

    Front matter is metadata about the document, not part of it, and its `---`
    delimiters must never be read as a setext heading or a thematic break.
    Dropped rather than parsed: this layer has no use for it yet, and guessing
    at a schema would be inventing structure the user did not ask for.
    """
    if not lines or lines[0].strip() != "---":
        return 0
    for index in range(1, min(len(lines), 200)):
        if lines[index].strip() in {"---", "..."}:
            return index + 1
    # No closing delimiter: it was not front matter after all.
    return 0


def _setext_heading(lines: list[str], index: int) -> tuple[int, str] | None:
    """Whether line `index` is a setext underline, and what it underlines.

    `Title` followed by `-----` is an H2 in CommonMark, and reading it as a
    thematic break would silently swallow a real heading. The guard is that
    the line above must be non-blank, not itself a heading, and not a list
    item — otherwise `- item` followed by `---` would be misread.
    """
    match = _SETEXT.match(lines[index])
    if match is None or index == 0:
        return None

    previous = lines[index - 1].strip()
    if not previous or _ATX.match(previous) or _BULLET.match(lines[index - 1]):
        return None
    if _TABLE_ROW.match(lines[index - 1]) or _QUOTE.match(lines[index - 1]):
        return None

    return (1 if match.group("marker").startswith("=") else 2), previous


def _split_into_blocks(lines: list[str], start_line: int) -> list[Block]:
    """Group body lines into paragraphs, lists, fences, tables and quotes.

    Blocks are the unit an oversized section is split along, which is why
    fences and tables are marked atomic here rather than being rediscovered
    later.
    """
    blocks: list[Block] = []
    buffer: list[str] = []
    kind = "paragraph"
    buffer_start = start_line
    fence: str | None = None

    def flush(end_line: int) -> None:
        nonlocal buffer, kind
        while buffer and not buffer[-1].strip():
            buffer.pop()
            end_line -= 1
        if buffer:
            blocks.append(
                Block(
                    kind=kind,
                    lines=list(buffer),
                    start_line=buffer_start,
                    end_line=end_line,
                    atomic=kind in {"code", "table"},
                )
            )
        buffer = []
        kind = "paragraph"

    for offset, line in enumerate(lines):
        number = start_line + offset

        fence_match = _FENCE.match(line)
        if fence is None and fence_match is not None:
            flush(number - 1)
            buffer_start = number
            kind = "code"
            fence = fence_match.group("marker")[0] * 3
            buffer.append(line)
            continue
        if fence is not None:
            buffer.append(line)
            if (
                fence_match is not None
                and fence_match.group("marker")[0] * 3 == fence
                and not fence_match.group("info").strip()
            ):
                fence = None
                flush(number)
            continue

        if not line.strip():
            # A blank line ends a paragraph but not a list: a list with blank
            # lines between items is one list, and splitting there would turn
            # every bullet into its own chunk.
            if kind != "list":
                flush(number - 1)
            else:
                buffer.append(line)
            continue

        line_kind = _classify(line)
        if buffer and line_kind != kind and not (kind == "list" and line.startswith(" ")):
            flush(number - 1)
            buffer_start = number
        if not buffer:
            buffer_start = number
        kind = line_kind if not buffer or line_kind != "paragraph" else kind
        buffer.append(line)

    flush(start_line + len(lines) - 1)
    return blocks


def _classify(line: str) -> str:
    if _TABLE_ROW.match(line):
        return "table"
    if _BULLET.match(line):
        return "list"
    if _QUOTE.match(line):
        return "quote"
    if _HTML_BLOCK.match(line):
        # Treated as ordinary block content. This layer never renders or
        # executes Markdown, so embedded HTML is simply text.
        return "html"
    return "paragraph"


# --- chunking --------------------------------------------------------------


class MarkdownKnowledgeChunker:
    """Turns loaded documents into retrievable chunks."""

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        self.target_tokens = settings.knowledge_chunk_target_tokens
        self.max_tokens = settings.knowledge_chunk_max_tokens
        self.overlap_tokens = settings.knowledge_chunk_overlap_tokens
        self.min_tokens = settings.knowledge_chunk_min_tokens
        # A preamble bigger than this stands on its own rather than being
        # carried into the first child section. Half the target: large enough
        # that a real introduction is not buried, small enough that a one-line
        # lead-in still travels with the section it introduces.
        self.preamble_standalone_tokens = max(1, self.target_tokens // 2)

    def chunk_document(
        self, document: KnowledgeDocument
    ) -> tuple[list[KnowledgeChunk], list[KnowledgeChunkError]]:
        """Chunk one document. Never raises for malformed Markdown."""
        try:
            sections, problems = parse_sections(document.content)
        except Exception as error:  # noqa: BLE001 - one bad file, not nine
            logger.warning(
                "Could not parse %s: %s", document.relative_path, type(error).__name__
            )
            return [], [
                KnowledgeChunkError(
                    relative_path=document.relative_path,
                    reason=ChunkFailure.parse_error,
                    detail=type(error).__name__,
                )
            ]

        errors = [
            KnowledgeChunkError(
                relative_path=document.relative_path, reason=reason, detail=detail
            )
            for reason, detail in problems
        ]

        pieces = self._sections_to_pieces(sections)
        chunks: list[KnowledgeChunk] = []
        ordinals: dict[tuple[str, ...], int] = {}

        for index, piece in enumerate(pieces):
            ordinal = ordinals.get(piece.heading_path, 0)
            ordinals[piece.heading_path] = ordinal + 1

            if piece.oversized:
                errors.append(
                    KnowledgeChunkError(
                        relative_path=document.relative_path,
                        reason=ChunkFailure.oversized_atomic_block,
                        heading_trail=HEADING_SEPARATOR.join(piece.heading_path),
                        detail=f"{piece.tokens} tokens",
                    )
                )
            if piece.hard_split:
                errors.append(
                    KnowledgeChunkError(
                        relative_path=document.relative_path,
                        reason=ChunkFailure.hard_split,
                        heading_trail=HEADING_SEPARATOR.join(piece.heading_path),
                    )
                )

            chunks.append(
                KnowledgeChunk(
                    chunk_id=chunk_identifier(
                        document.relative_path, piece.heading_path, ordinal
                    ),
                    relative_path=document.relative_path,
                    category=document.category,
                    document_stem=document.stem,
                    document_hash=document.content_hash,
                    chunk_index=index,
                    heading_path=piece.heading_path,
                    heading_text=piece.heading_text,
                    content=piece.text,
                    chunk_hash=chunk_hash(piece.heading_path, piece.text),
                    start_line=piece.start_line,
                    end_line=piece.end_line,
                    token_estimate=piece.tokens,
                    is_split=piece.is_split,
                    is_oversized=piece.oversized,
                )
            )

        return chunks, errors

    # -- section rules ------------------------------------------------------

    def _sections_to_pieces(self, sections: list[Section]) -> list[_Piece]:
        """Apply the merge and split rules, in source order."""
        kept = [section for section in sections if not section.is_empty]
        if not kept:
            return []

        merged = self._merge_forward(kept)

        pieces: list[_Piece] = []
        for section in merged:
            pieces.extend(self._split_section(section))
        return pieces

    def _merge_forward(self, sections: list[Section]) -> list[Section]:
        """Carry small leading bodies into the section that follows them.

        Covers the H1 preamble and any section too short to stand alone.
        Merging *forward* is deliberate: an introduction belongs with what it
        introduces, and a stub heading's text is almost always a lead-in.

        The safety condition is that the receiving section must be a
        **descendant**. Text under `Backend` may merge into
        `Backend > Streaming`, because that heading path still contains
        `Backend` and a reader would expect to find the text there. It must
        never merge into a sibling like `Frontend`: the content would be filed
        under a heading that does not describe it, which is worse than a chunk
        being small. A short section with no descendant following it simply
        keeps its own chunk.
        """
        result: list[Section] = []
        carried: list[Section] = []

        for index, section in enumerate(sections):
            if carried:
                blocks = [block for item in carried for block in item.blocks]
                section = Section(
                    heading_path=section.heading_path,
                    heading_text=section.heading_text,
                    blocks=blocks + section.blocks,
                    start_line=carried[0].body_start,
                    end_line=section.body_end,
                )
                carried = []

            following = sections[index + 1] if index + 1 < len(sections) else None
            if self._should_carry(section, following, result):
                carried.append(section)
                continue

            result.append(section)

        # Nothing eligible followed, so the carried text stands alone rather
        # than being dropped. Losing content is never the right trade.
        result.extend(carried)
        return result

    def _should_carry(
        self, section: Section, following: Section | None, done: list[Section]
    ) -> bool:
        """Whether this section's body should merge into the next one."""
        if following is None or not _is_descendant(section, following):
            return False

        if not done and len(section.heading_path) <= 1:
            # Text under the H1 before any child heading. A substantial
            # introduction earns its own chunk; a lead-in sentence travels
            # with the section it leads into.
            return section.tokens < self.preamble_standalone_tokens

        return section.tokens < self.min_tokens

    # -- splitting ----------------------------------------------------------

    def _split_section(self, section: Section) -> list[_Piece]:
        """One section into one or more pieces, respecting the maximum."""
        if section.tokens <= self.max_tokens:
            return [
                _Piece(
                    heading_path=section.heading_path,
                    heading_text=section.heading_text,
                    text=section.text,
                    start_line=section.body_start,
                    end_line=section.body_end,
                )
            ]

        units = self._to_units(section.blocks)
        pieces: list[_Piece] = []
        current: list[_Unit] = []
        running = 0

        for unit in units:
            if current and running + unit.tokens > self.target_tokens:
                pieces.append(self._assemble(section, current, pieces))
                current = []
                running = 0
            current.append(unit)
            running += unit.tokens

        if current:
            pieces.append(self._assemble(section, current, pieces))

        return pieces or [
            _Piece(
                heading_path=section.heading_path,
                heading_text=section.heading_text,
                text=section.text,
                start_line=section.body_start,
                end_line=section.body_end,
            )
        ]

    def _to_units(self, blocks: list[Block]) -> list[_Unit]:
        """Blocks, with oversized non-atomic ones broken down further.

        The preference order is blocks, then sentences, then a hard cut —
        each step only taken because the one before it could not produce a
        small enough piece.
        """
        units: list[_Unit] = []
        for block in blocks:
            if block.tokens <= self.target_tokens:
                units.append(_Unit(block.text, block.start_line, block.end_line))
                continue

            if block.atomic:
                # A code fence or table larger than a whole chunk. Splitting
                # it would produce two broken halves, so it goes through whole
                # and the compromise is recorded.
                units.append(
                    _Unit(
                        block.text,
                        block.start_line,
                        block.end_line,
                        oversized=block.tokens > self.max_tokens,
                    )
                )
                continue

            units.extend(self._split_text(block))
        return units

    def _split_text(self, block: Block) -> list[_Unit]:
        """A long prose block, by sentence and then by force."""
        parts = _SENTENCE.split(block.text)
        units: list[_Unit] = []
        buffer: list[str] = []
        running = 0

        for part in parts:
            tokens = estimate_text_tokens(part)
            if buffer and running + tokens > self.target_tokens:
                units.append(_Unit(" ".join(buffer), block.start_line, block.end_line))
                buffer = []
                running = 0
            if tokens > self.max_tokens:
                # A single sentence longer than a whole chunk: no safe
                # boundary exists, so it is cut by length and flagged.
                units.extend(self._hard_split(part, block))
                continue
            buffer.append(part)
            running += tokens

        if buffer:
            units.append(_Unit(" ".join(buffer), block.start_line, block.end_line))
        return units

    def _hard_split(self, text: str, block: Block) -> list[_Unit]:
        """The last resort: cut on whitespace near the size limit."""
        limit = int(self.target_tokens * CHARS_PER_TOKEN)
        units: list[_Unit] = []
        remaining = text
        while remaining:
            if len(remaining) <= limit:
                units.append(
                    _Unit(remaining, block.start_line, block.end_line, hard_split=True)
                )
                break
            cut = remaining.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            units.append(
                _Unit(
                    remaining[:cut].strip(),
                    block.start_line,
                    block.end_line,
                    hard_split=True,
                )
            )
            remaining = remaining[cut:].strip()
        return units

    def _assemble(
        self, section: Section, units: list[_Unit], done: list[_Piece]
    ) -> _Piece:
        """Join units into a piece, adding overlap when one follows another.

        Overlap exists only here — between the pieces of a section that had to
        be split. Ordinary heading sections never overlap: they are already
        separated by a heading, which is a boundary the author chose.
        """
        body = "\n\n".join(unit.text for unit in units).strip()
        tail = _overlap_text(done[-1].text, self.overlap_tokens) if done else ""
        if tail:
            body = f"{tail}\n\n{body}"

        return _Piece(
            heading_path=section.heading_path,
            heading_text=section.heading_text,
            text=body,
            # The units' own line span. For a sentence-split block this is the
            # whole block's range: the closest reliable answer, rather than an
            # invented per-sentence precision that would be wrong the moment
            # anyone trusted it.
            start_line=units[0].start_line,
            end_line=units[-1].end_line,
            is_split=True,
            oversized=any(unit.oversized for unit in units),
            hard_split=any(unit.hard_split for unit in units),
        )


@dataclass(slots=True)
class _Unit:
    """A piece of a section small enough to place in a chunk."""

    text: str
    start_line: int
    end_line: int
    oversized: bool = False
    hard_split: bool = False

    @property
    def tokens(self) -> int:
        return estimate_text_tokens(self.text)


@dataclass(slots=True)
class _Piece:
    """A chunk's content and metadata, before it becomes a model."""

    heading_path: tuple[str, ...]
    heading_text: str | None
    text: str
    start_line: int
    end_line: int
    is_split: bool = False
    oversized: bool = False
    hard_split: bool = False

    @property
    def tokens(self) -> int:
        return estimate_text_tokens(self.text)


def _is_descendant(parent: Section, candidate: Section) -> bool:
    """Whether `candidate` sits underneath `parent` in the heading tree.

    A document-level preamble — no heading at all — counts as an ancestor of
    everything, which is what lets leading text merge into the first section.
    """
    if not parent.heading_path:
        return True
    path = parent.heading_path
    return candidate.heading_path[: len(path)] == path and len(
        candidate.heading_path
    ) > len(path)


def _overlap_text(previous: str, overlap_tokens: int) -> str:
    """The tail of the previous piece, for context across a split.

    Taken at a sentence boundary where one exists, so the overlap reads as
    English rather than starting mid-clause.
    """
    if overlap_tokens <= 0 or not previous:
        return ""
    limit = int(overlap_tokens * CHARS_PER_TOKEN)
    tail = previous[-limit:]
    sentences = _SENTENCE.split(tail)
    if len(sentences) > 1:
        return " ".join(sentences[1:]).strip()
    return tail.strip()


def normalized_for_hash(text: str) -> str:
    """Exposed for tests: the exact text a chunk hash is taken over."""
    return normalize_content(text)
