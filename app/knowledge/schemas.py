"""What a loaded knowledge document is, and what went wrong loading it.

Everything here is deterministic. No field on `KnowledgeDocument` requires a
model call, a network request or a judgement — the category comes from the
directory, the hash from the bytes, the rest from the path. That is a property
worth stating because it is what makes the whole ingestion layer free to run,
cheap to test, and identical on every machine.
"""

from __future__ import annotations

import hashlib
from enum import Enum

from pydantic import BaseModel, Field

# The only extension this step loads. Deliberately a frozenset rather than a
# string check: Step 3 and beyond may add `.txt`, and one place should decide.
SUPPORTED_EXTENSIONS = frozenset({".md"})

# Used when a file sits directly in the knowledge root with no directory to
# take a category from. A real word rather than "" or None, so grouping,
# sorting and display never have to special-case it.
UNCATEGORISED = "uncategorised"

# How a heading path is joined, for display and for hashing alike. One
# constant so a stored hash can never drift from a rendered breadcrumb.
HEADING_SEPARATOR = " > "


def content_hash(text: str) -> str:
    """A stable SHA-256 of a document's normalised content.

    Two properties are load-bearing for later steps.

    It must be **stable across processes**, which rules out Python's built-in
    `hash()`: that is randomised per interpreter run by default, so a value
    persisted today would not match the same file tomorrow.

    And it must be **stable across platforms**, which is why line endings are
    normalised first. The same file checked out on Windows and on Linux
    differs by CRLF alone; hashing the raw bytes would report every document
    as changed the moment it crossed machines, and re-chunking and re-embedding
    a whole knowledge base for that would be pure waste.
    """
    return hashlib.sha256(normalize_content(text).encode("utf-8")).hexdigest()


def normalize_content(text: str) -> str:
    """Line endings unified and trailing whitespace removed.

    Only these two. The document's own text — its spacing, its Markdown, its
    Unicode — is left exactly as written, because this is the user's file and
    the loader's job is to read it, not to tidy it.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


class LoadFailure(str, Enum):
    """Why one file did not become a document.

    An enum rather than free text so a caller can count failures by kind, and
    so the CLI can phrase each one in its own words instead of printing
    whatever an exception happened to say.
    """

    empty = "empty"                    # nothing but whitespace
    unreadable = "unreadable"          # permissions, a lock, a vanished file
    invalid_encoding = "invalid_encoding"  # not valid UTF-8
    outside_root = "outside_root"      # a symlink escaping the knowledge root
    too_large = "too_large"


class KnowledgeDocument(BaseModel):
    """One Markdown file, loaded.

    Frozen: a document describes a file at the moment it was read. Mutating one
    would produce an object whose `content_hash` no longer matches its
    `content`, which is precisely the check later steps will rely on.
    """

    model_config = {"frozen": True}

    # The stable public identifier: POSIX-style and relative to the knowledge
    # root, so it is the same string on Windows and Linux and safe to persist.
    # `projects/bhishma.md`, never `projects\bhishma.md` and never
    # `D:\Desktop files\Bhishma Ai\data\projects\bhishma.md`.
    relative_path: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    stem: str = Field(min_length=1)
    extension: str

    # The first directory below the knowledge root. See `category_for`.
    category: str = Field(min_length=1)

    content: str = Field(min_length=1)
    content_hash: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)

    @property
    def line_count(self) -> int:
        return self.content.count("\n") + 1

    def summary_line(self) -> str:
        """One safe line for a listing. Never the document's content."""
        return (
            f"{self.relative_path} "
            f"[{self.category}] {_human_size(self.size_bytes)} "
            f"{self.content_hash[:12]}"
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<KnowledgeDocument {self.relative_path} ({self.category})>"


class KnowledgeLoadError(BaseModel):
    """One file that could not be loaded, described safely.

    `detail` is a short reason, never a traceback and never a filesystem path
    beyond the relative one — the same rule the HTTP layer follows, applied
    here because this is destined for a CLI a person reads.
    """

    model_config = {"frozen": True}

    relative_path: str
    reason: LoadFailure
    detail: str = ""

    def describe(self) -> str:
        return f"{self.relative_path}: {_REASONS[self.reason]}"


_REASONS: dict[LoadFailure, str] = {
    LoadFailure.empty: "the file is empty",
    LoadFailure.unreadable: "the file could not be read",
    LoadFailure.invalid_encoding: "the file is not valid UTF-8",
    LoadFailure.outside_root: "the file points outside the knowledge folder",
    LoadFailure.too_large: "the file is too large to load",
}


class KnowledgeLoadResult(BaseModel):
    """The outcome of one scan of the knowledge base."""

    model_config = {"frozen": True}

    documents: list[KnowledgeDocument] = Field(default_factory=list)
    errors: list[KnowledgeLoadError] = Field(default_factory=list)
    files_discovered: int = 0

    @property
    def files_loaded(self) -> int:
        return len(self.documents)

    @property
    def files_skipped(self) -> int:
        return len(self.errors)

    @property
    def ok(self) -> bool:
        """Whether every discovered file became a document."""
        return not self.errors

    def categories(self) -> list[str]:
        """Distinct categories present, in display order."""
        return sorted({document.category for document in self.documents})

    def by_category(self) -> dict[str, list[KnowledgeDocument]]:
        """Documents grouped for display, each group in path order.

        Insertion order follows `categories()`, so iterating this is
        alphabetical without the caller having to sort again.
        """
        grouped: dict[str, list[KnowledgeDocument]] = {
            category: [] for category in self.categories()
        }
        for document in self.documents:
            grouped[document.category].append(document)
        return grouped

    def total_bytes(self) -> int:
        return sum(document.size_bytes for document in self.documents)

    def render(self) -> str:
        """A counts-only summary. Safe to log and safe to print."""
        return (
            f"{self.files_discovered} discovered, "
            f"{self.files_loaded} loaded, "
            f"{self.files_skipped} skipped, "
            f"{len(self.categories())} categories"
        )


def category_for(relative_parts: tuple[str, ...]) -> str:
    """The category for a path relative to the knowledge root.

    The first directory below the root, so `learning/python/oop.md` is
    `learning` rather than `python`. Nesting is for the author's convenience;
    flattening the category to the top level keeps the vocabulary small enough
    to be useful for grouping and, later, for filtering retrieval.

    A file directly in the root has no directory to name it, and gets
    `UNCATEGORISED` rather than an empty string.
    """
    return relative_parts[0] if len(relative_parts) > 1 else UNCATEGORISED


def _human_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    return f"{size_bytes / 1024:.1f} KB"


# --- chunks ----------------------------------------------------------------
#
# A `KnowledgeDocument` is source-level metadata: one file as it exists on
# disk. A `KnowledgeChunk` is retrieval-level metadata: one section of that
# file, sized to stand alone as an answer.
#
# Keeping both matters because they change for different reasons. A document
# changes when you edit the file; a chunk changes when you edit *that
# section*. Carrying both hashes is what will let the next step re-embed three
# sections instead of nine documents.


def chunk_hash(heading_path: tuple[str, ...], content: str) -> str:
    """A stable SHA-256 over a chunk's meaning, not only its text.

    The heading path is hashed alongside the body deliberately. Renaming a
    section from "Considered" to "Rejected" leaves every body byte identical
    while reversing what the passage means; a hash that ignored the heading
    would call that chunk unchanged and keep serving the old embedding.
    """
    joined = HEADING_SEPARATOR.join(heading_path)
    body = normalize_content(content)
    return hashlib.sha256((joined + "\n" + body).encode("utf-8")).hexdigest()


def chunk_identifier(
    relative_path: str, heading_path: tuple[str, ...], ordinal: int
) -> str:
    """A deterministic id for a chunk's *position* in a document.

    Not content-addressed, on purpose. The id must survive an edit so a later
    step can say "this chunk changed" rather than "an old chunk vanished and a
    new one appeared". `chunk_hash` answers what changed; this answers which
    chunk it is.

    The ordinal counts within the heading path rather than across the whole
    document. Using the document-wide `chunk_index` would mean inserting one
    section at the top renumbers every chunk below it, invalidating ids for
    sections nobody touched. Scoping to the heading path keeps unrelated
    sections stable, and repeated heading names — which Markdown allows — stay
    separated by the ordinal.
    """
    joined = HEADING_SEPARATOR.join(heading_path)
    key = relative_path + "|" + joined + "|" + str(ordinal)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


class ChunkFailure(str, Enum):
    """Why a section needed an exception to the normal chunking rules.

    None of these discard content. They record that something had to be
    compromised, so a tidy run can be told apart from one that struggled.
    """

    unclosed_code_fence = "unclosed_code_fence"
    oversized_atomic_block = "oversized_atomic_block"
    hard_split = "hard_split"
    parse_error = "parse_error"


class KnowledgeChunkError(BaseModel):
    """One compromise or failure while chunking, described safely."""

    model_config = {"frozen": True}

    relative_path: str
    reason: ChunkFailure
    heading_trail: str = ""
    detail: str = ""

    def describe(self) -> str:
        where = f" at {self.heading_trail}" if self.heading_trail else ""
        return f"{self.relative_path}{where}: {_CHUNK_REASONS[self.reason]}"


_CHUNK_REASONS: dict[ChunkFailure, str] = {
    ChunkFailure.unclosed_code_fence: "a code fence is never closed",
    ChunkFailure.oversized_atomic_block: (
        "a code block or table is larger than one chunk and was kept whole"
    ),
    ChunkFailure.hard_split: "a passage had no safe boundary and was split mid-text",
    ChunkFailure.parse_error: "the section could not be parsed",
}


class KnowledgeChunk(BaseModel):
    """One retrievable section of a document.

    Frozen for the same reason `KnowledgeDocument` is: `content`,
    `heading_path` and `chunk_hash` must stay consistent, and they are exactly
    what the next step will trust when deciding whether to spend an embedding
    request.
    """

    model_config = {"frozen": True}

    # Stable across re-chunking of an unchanged document.
    chunk_id: str = Field(min_length=1)

    # Carried from the document so a chunk is self-describing and a retrieval
    # result can cite its source without a second lookup.
    relative_path: str = Field(min_length=1)
    category: str = Field(min_length=1)
    document_stem: str = Field(min_length=1)
    document_hash: str = Field(min_length=64, max_length=64)

    # Position within the document, in source order, from 0.
    chunk_index: int = Field(ge=0)

    # Structured rather than pre-joined: a tuple can be filtered by parent
    # heading, rendered as breadcrumbs, or turned into an embedding prefix.
    # A joined string can only be displayed.
    heading_path: tuple[str, ...] = ()
    # This chunk's own heading — the last element of the path, or None for a
    # document with no headings at all.
    heading_text: str | None = None

    content: str = Field(min_length=1)
    chunk_hash: str = Field(min_length=64, max_length=64)

    # 1-based and inclusive, into the document's normalised content.
    start_line: int | None = None
    end_line: int | None = None

    token_estimate: int = Field(ge=0)

    # One piece of a section that had to be split. Useful for diagnostics, and
    # for future retrieval that may prefer to pull in a neighbour rather than
    # answer from half a section.
    is_split: bool = False
    # An atomic block — a code fence or a table — pushed this chunk past the
    # configured maximum rather than be corrupted.
    is_oversized: bool = False

    @property
    def heading_trail(self) -> str:
        """The heading path for display: `Python > Functions > Lambdas`."""
        return HEADING_SEPARATOR.join(self.heading_path)

    @property
    def contextual_content(self) -> str:
        """The chunk as it should be *searched*, not as it is stored.

        A section body often makes no sense alone: "Uses SSE." means nothing
        without knowing it sits under `Bhishma > Backend > Streaming`.
        Retrieval needs that context, but baking it into `content` would
        duplicate the headings into every stored chunk and freeze a display
        decision into the data. So it is derived here and the caller chooses.
        """
        lines = [f"Document: {self.document_stem}"]
        if self.heading_path:
            lines.append(f"Section: {self.heading_trail}")
        lines.append("")
        lines.append(self.content)
        return "\n".join(lines)

    def preview(self, limit: int = 120) -> str:
        """A short one-line excerpt, for a CLI that must not dump a file."""
        flattened = " ".join(self.content.split())
        if len(flattened) <= limit:
            return flattened
        return flattened[:limit].rstrip() + "…"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<KnowledgeChunk {self.relative_path}#{self.chunk_index} "
            f"{self.heading_trail!r}>"
        )


class KnowledgeChunkingResult(BaseModel):
    """The outcome of loading and chunking the whole knowledge base.

    Loading errors are carried through rather than replaced. A document that
    failed to load produces no chunks, and dropping the reason here would
    leave a caller looking at a missing file with no explanation.
    """

    model_config = {"frozen": True}

    chunks: list[KnowledgeChunk] = Field(default_factory=list)
    load_errors: list[KnowledgeLoadError] = Field(default_factory=list)
    chunk_errors: list[KnowledgeChunkError] = Field(default_factory=list)
    documents_loaded: int = 0
    files_discovered: int = 0

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def ok(self) -> bool:
        return not self.load_errors and not self.chunk_errors

    def by_document(self) -> dict[str, list[KnowledgeChunk]]:
        """Chunks grouped by source, each group in chunk order."""
        grouped: dict[str, list[KnowledgeChunk]] = {}
        for chunk in self.chunks:
            grouped.setdefault(chunk.relative_path, []).append(chunk)
        return grouped

    def token_stats(self) -> dict[str, int]:
        """Min, max, average and total tokens. Empty-safe."""
        sizes = [chunk.token_estimate for chunk in self.chunks]
        if not sizes:
            return {"min": 0, "max": 0, "average": 0, "total": 0}
        return {
            "min": min(sizes),
            "max": max(sizes),
            "average": round(sum(sizes) / len(sizes)),
            "total": sum(sizes),
        }

    def render(self) -> str:
        """Counts only. Safe to log and safe to print."""
        stats = self.token_stats()
        return (
            f"{self.documents_loaded} document(s), {self.total_chunks} chunk(s), "
            f"{stats['min']}-{stats['max']} tokens (avg {stats['average']}), "
            f"{len(self.load_errors)} load error(s), "
            f"{len(self.chunk_errors)} chunking note(s)"
        )
