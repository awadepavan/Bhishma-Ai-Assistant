"""Finding and reading the Markdown files under the knowledge root.

Read-only, without exception. This module opens files and never creates,
renames, moves, rewrites or reformats one. The `data/` directory is the user's
own writing and the source of truth; a loader that "helpfully" normalised
their Markdown would be destroying the thing it exists to read.

It also does not chunk, embed, search, or call a model. One filesystem scan
and one read per file, and it hands back typed objects.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.knowledge.schemas import (
    SUPPORTED_EXTENSIONS,
    KnowledgeDocument,
    KnowledgeLoadError,
    KnowledgeLoadResult,
    LoadFailure,
    category_for,
    content_hash,
    normalize_content,
)

logger = logging.getLogger(__name__)

# Directories never descended into. Two different reasons, both worth the
# explicitness: `.venv` and `node_modules` contain thousands of Markdown files
# belonging to other people's packages, and a knowledge base silently
# absorbing a dependency's README would be both wrong and slow. The dotted
# ones are tool state, not writing.
IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".next",
        ".pytest_cache",
        ".ruff_cache",
        "test-results",
        "site-packages",
    }
)

# A knowledge document is prose someone wrote. Anything at this size is a
# dump, an export or a mistake, and reading it into memory whole — which is
# what this loader does — should not be how we find that out.
MAX_DOCUMENT_BYTES = 5 * 1024 * 1024


class MarkdownKnowledgeLoader:
    """Loads every supported document under one root directory."""

    def __init__(
        self,
        root: Path | str,
        *,
        max_bytes: int = MAX_DOCUMENT_BYTES,
    ) -> None:
        # Resolved once, here, so every later containment check compares two
        # absolute real paths rather than two spellings of the same place.
        self.root = Path(root).expanduser().resolve()
        self.max_bytes = max_bytes

    @property
    def exists(self) -> bool:
        return self.root.is_dir()

    def load(self) -> KnowledgeLoadResult:
        """Discover, read and validate every document under the root.

        Never raises for a bad file. One unreadable document must not cost the
        user their other eight, so failures are collected and returned
        alongside whatever did load.
        """
        if not self.exists:
            # Not an error: a knowledge base you have not created yet is
            # simply empty, and Bhishma works perfectly well without one.
            logger.info("No knowledge directory at %s", self.root.name)
            return KnowledgeLoadResult()

        paths = self.discover()
        documents: list[KnowledgeDocument] = []
        errors: list[KnowledgeLoadError] = []

        for path in paths:
            document, error = self._load_one(path)
            if document is not None:
                documents.append(document)
            elif error is not None:
                errors.append(error)

        result = KnowledgeLoadResult(
            documents=documents, errors=errors, files_discovered=len(paths)
        )
        # Counts only. The contents of these files are the user's private
        # writing and have no business in a log line.
        logger.info("Knowledge base: %s", result.render())
        for error in errors:
            logger.warning("Skipped %s (%s)", error.relative_path, error.reason.value)
        return result

    # -- discovery ----------------------------------------------------------

    def discover(self) -> list[Path]:
        """Supported files under the root, in deterministic order.

        Sorted by the POSIX relative path rather than left in filesystem
        order, which differs between platforms and even between runs. Every
        consumer downstream — chunk indices, test assertions, CLI output —
        benefits from the same file always being in the same position.
        """
        found: list[tuple[str, Path]] = []
        for extension in sorted(SUPPORTED_EXTENSIONS):
            for path in self.root.rglob(f"*{extension}"):
                if not self._is_eligible(path):
                    continue
                found.append((self.relative_path(path), path))

        found.sort(key=lambda pair: pair[0])
        return [path for _, path in found]

    def _is_eligible(self, path: Path) -> bool:
        """Whether a discovered path should be read at all."""
        try:
            if not path.is_file():
                # `rglob` matches directories too, and a directory named
                # `notes.md` is a real thing people create by accident.
                return False
        except OSError:
            return False

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False

        parts = path.relative_to(self.root).parts
        if any(part in IGNORED_DIRECTORIES for part in parts[:-1]):
            return False
        # Hidden files and anything inside a hidden directory. These are tool
        # state and drafts, not documents someone meant to publish to Bhishma.
        return not any(part.startswith(".") for part in parts)

    def relative_path(self, path: Path) -> str:
        """The stable public identifier for a file.

        POSIX separators always, so an identifier persisted on Windows still
        matches the same document on Linux. `pathlib` would otherwise hand
        back `projects\\bhishma.md`, and a backslash in a stored key is a
        portability bug waiting to be discovered much later.
        """
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            # Only reachable for a path outside the root, which the caller
            # rejects — but returning the bare name is safer than leaking an
            # absolute filesystem path into an identifier.
            return path.name

    def _within_root(self, path: Path) -> bool:
        """Whether a path really resolves inside the knowledge root.

        Checked after resolution, not before. `data/` on this machine also
        holds the SQLite database, and the knowledge root is a directory the
        user edits freely — a symlink pointing at `.env`, at the repository's
        source, or at anything else outside the root must not be able to
        become a knowledge document just because it is named `notes.md`.
        """
        try:
            return path.resolve().is_relative_to(self.root)
        except (OSError, ValueError):
            return False

    # -- reading ------------------------------------------------------------

    def _load_one(
        self, path: Path
    ) -> tuple[KnowledgeDocument | None, KnowledgeLoadError | None]:
        relative = self.relative_path(path)

        if not self._within_root(path):
            logger.warning("Refused %s: resolves outside the knowledge folder", relative)
            return None, KnowledgeLoadError(
                relative_path=relative, reason=LoadFailure.outside_root
            )

        try:
            size = path.stat().st_size
        except OSError as error:
            return None, _error(relative, LoadFailure.unreadable, error)

        if size > self.max_bytes:
            return None, KnowledgeLoadError(
                relative_path=relative,
                reason=LoadFailure.too_large,
                detail=f"{size} bytes",
            )

        try:
            # Explicit UTF-8, never the platform default. On Windows that
            # default is cp1252, which silently mangles an em dash and outright
            # fails on Devanagari — and this project has been bitten by exactly
            # that before.
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            return None, _error(relative, LoadFailure.invalid_encoding, error)
        except OSError as error:
            return None, _error(relative, LoadFailure.unreadable, error)

        content = normalize_content(raw)
        if not content:
            # A deliberate policy, not an oversight: an empty or
            # whitespace-only file is skipped and reported. It is almost always
            # a placeholder the user has not written yet, and carrying it
            # forward would produce a document with nothing to say, a chunk
            # with no text, and eventually a vector of noise.
            return None, KnowledgeLoadError(
                relative_path=relative, reason=LoadFailure.empty
            )

        parts = path.relative_to(self.root).parts
        return (
            KnowledgeDocument(
                relative_path=relative,
                filename=path.name,
                stem=path.stem,
                extension=path.suffix.lower(),
                category=category_for(parts),
                content=content,
                content_hash=content_hash(content),
                # The file's real size on disk, not the normalised length:
                # this describes the file, and the hash describes the text.
                size_bytes=size,
            ),
            None,
        )


def _error(relative: str, reason: LoadFailure, error: Exception) -> KnowledgeLoadError:
    """A short, safe description. Never a traceback, never an absolute path."""
    return KnowledgeLoadError(
        relative_path=relative, reason=reason, detail=type(error).__name__
    )
