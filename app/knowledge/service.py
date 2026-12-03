"""The knowledge base as the rest of the application sees it.

Thin by design. It exists for two reasons that a bare loader does not cover:
callers should not each have to know where the knowledge root is configured,
and a listing followed by a lookup should not mean two full filesystem scans.

Everything else — chunking, indexing, retrieval — belongs to later steps and
is deliberately absent. There is no database here, no embedding, no search,
and nothing that touches `ChatService` or the agent's prompt.

It is synchronous, unlike `MemoryService` and `ConversationMaintenanceService`.
Those are async because they wait on a database or a provider; this reads local
files and would gain nothing but ceremony from `async`.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.config import Settings, get_settings
from app.knowledge.chunker import MarkdownKnowledgeChunker
from app.knowledge.loader import MarkdownKnowledgeLoader
from app.knowledge.schemas import (
    KnowledgeChunk,
    KnowledgeChunkError,
    KnowledgeChunkingResult,
    KnowledgeDocument,
    KnowledgeLoadResult,
)

logger = logging.getLogger(__name__)


class KnowledgeService:
    """Loads the knowledge base once and answers questions about it."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        root: Path | str | None = None,
    ) -> None:
        settings = settings or get_settings()
        self._loader = MarkdownKnowledgeLoader(root or settings.knowledge_dir)
        self._chunker = MarkdownKnowledgeChunker(settings)
        self._result: KnowledgeLoadResult | None = None
        self._chunks: KnowledgeChunkingResult | None = None

    @property
    def root(self) -> Path:
        return self._loader.root

    @property
    def exists(self) -> bool:
        """Whether the knowledge directory is there at all."""
        return self._loader.exists

    def load(self, *, refresh: bool = False) -> KnowledgeLoadResult:
        """The current knowledge base, scanning the filesystem if needed.

        Cached, because the common pattern is "list, then look one up" and a
        second scan for that would be waste. `refresh=True` re-reads from disk,
        which is the honest way to pick up an edit — the cache holds a snapshot
        and does not pretend to watch the directory.
        """
        if self._result is None or refresh:
            self._result = self._loader.load()
            # Chunks are derived from documents, so a reload invalidates them.
            self._chunks = None
        return self._result

    def documents(self, *, category: str | None = None) -> list[KnowledgeDocument]:
        """Loaded documents, optionally narrowed to one category."""
        documents = self.load().documents
        if category is None:
            return documents
        wanted = category.strip().casefold()
        return [item for item in documents if item.category.casefold() == wanted]

    def get(self, relative_path: str) -> KnowledgeDocument | None:
        """One document by its stable identifier, or None.

        Accepts a Windows-style path as a convenience, since that is what a
        user copying from Explorer will paste, but the canonical form on a
        document is always POSIX.
        """
        wanted = relative_path.strip().replace("\\", "/").casefold()
        for document in self.load().documents:
            if document.relative_path.casefold() == wanted:
                return document
        return None

    def categories(self) -> list[str]:
        return self.load().categories()

    # -- chunks -------------------------------------------------------------

    def load_chunks(self, *, refresh: bool = False) -> KnowledgeChunkingResult:
        """Every document, split into retrievable sections.

        Each document is loaded once and parsed once. Loading errors are
        carried through rather than replaced: a file that never loaded
        produces no chunks, and dropping the reason here would leave a caller
        looking at a gap with no explanation.
        """
        if self._chunks is None or refresh:
            loaded = self.load(refresh=refresh)
            chunks: list[KnowledgeChunk] = []
            errors: list[KnowledgeChunkError] = []
            for document in loaded.documents:
                document_chunks, document_errors = self._chunker.chunk_document(document)
                chunks.extend(document_chunks)
                errors.extend(document_errors)

            self._chunks = KnowledgeChunkingResult(
                chunks=chunks,
                load_errors=loaded.errors,
                chunk_errors=errors,
                documents_loaded=loaded.files_loaded,
                files_discovered=loaded.files_discovered,
            )
            logger.info("Knowledge chunks: %s", self._chunks.render())
        return self._chunks

    def chunks_for(self, relative_path: str) -> list[KnowledgeChunk]:
        """Chunks of one document, in source order."""
        wanted = relative_path.strip().replace("\\", "/").casefold()
        return [
            chunk
            for chunk in self.load_chunks().chunks
            if chunk.relative_path.casefold() == wanted
        ]

    def status_line(self) -> str:
        """A safe one-line summary, for logs and the CLI header."""
        if not self.exists:
            return f"No knowledge folder at {self.root.name}/."
        return self.load().render()
