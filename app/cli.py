"""Terminal interface for Bhishma, with persistent conversations.

    .venv/Scripts/python.exe -m app.cli              # menu
    .venv/Scripts/python.exe -m app.cli "question"   # one-shot in a new chat

Everything except an actual chat turn runs entirely against the local
database, so browsing and managing conversations costs no Gemini quota.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid
from datetime import datetime, timezone

from app.config import Settings, get_settings
from app.conversation.rendering import render_summary
from app.database.database import dispose_engine, get_session_factory, healthcheck, init_database
from app.exceptions import BhishmaError
from app.knowledge.index import KnowledgeIndexService
from app.knowledge.retrieval import KnowledgeRetriever
from app.knowledge.service import KnowledgeService
from app.memory.embeddings.provider import build_embedding_provider
from app.memory.embeddings.service import EmbeddingService
from app.memory.maintenance import MemoryMaintenanceService
from app.memory.schemas import (
    MemoryAction,
    MemoryCandidate,
    MemoryCategory,
    MemorySource,
    MemoryView,
)
from app.memory.service import MemoryService, ProfileService
from app.providers.errors import translate_provider_error
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService, ConversationSummary

logger = logging.getLogger(__name__)

DEBUG_FLAGS = {"--debug", "-d"}
EXIT_WORDS = {"exit", "quit", ":q"}
BACK_WORDS = {"/back", "/menu"}
RULE = "─" * 46


def _force_utf8_output() -> None:
    """Windows consoles default to cp1252, which mangles em dashes and other
    punctuation coming back from the model."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass  # redirected stream; not fatal


def _configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _relative_time(moment: datetime) -> str:
    """`Today 15:30`, `Yesterday 21:10`, or `Aug 22` — like a chat sidebar."""
    now = datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone()
    days = (now.date() - moment.date()).days
    if days == 0:
        return f"Today {local:%H:%M}"
    if days == 1:
        return f"Yesterday {local:%H:%M}"
    if days < 365:
        return f"{local:%b %d}"
    return f"{local:%b %d, %Y}"


def _print_conversations(conversations: list[ConversationSummary]) -> None:
    if not conversations:
        print("\nNo conversations yet.\n")
        return
    print()
    for index, conversation in enumerate(conversations, start=1):
        plural = "s" if conversation.message_count != 1 else ""
        print(f"  [{index}] {conversation.title}")
        print(
            f"      {_relative_time(conversation.updated_at)}"
            f"  ·  {conversation.message_count} message{plural}"
        )
    print()


def _prompt(text: str) -> str | None:
    """Read a line, returning None if the user interrupts."""
    try:
        return input(text).strip()
    except (EOFError, KeyboardInterrupt):
        return None


def _sync(action):
    """Adapt a synchronous command to the menu's async action signature.

    Knowledge loading reads local files and awaits nothing, so making it
    `async` would be ceremony. This keeps the menu's one calling convention
    without forcing that shape onto code that does not need it.
    """

    async def run() -> None:
        action()

    return run


def _choose(conversations: list[ConversationSummary], action: str) -> ConversationSummary | None:
    """Pick one conversation from a numbered list."""
    _print_conversations(conversations)
    if not conversations:
        return None
    answer = _prompt(f"Number to {action} (blank to cancel): ")
    if not answer:
        return None
    if not answer.isdigit() or not 1 <= int(answer) <= len(conversations):
        print("That is not one of the listed numbers.\n")
        return None
    return conversations[int(answer) - 1]


class BhishmaCLI:
    def __init__(self, settings: Settings, *, debug: bool = False) -> None:
        self.debug = debug
        self.settings = settings
        factory = get_session_factory(settings)

        # Built once and shared for the session, so the query cache and the
        # quota cooldown persist across commands. A misconfigured provider is
        # not fatal: retrieval simply stays lexical.
        self.embeddings: EmbeddingService | None
        try:
            self.embeddings = EmbeddingService(
                build_embedding_provider(settings),
                batch_size=settings.embedding_batch_size,
                cooldown_seconds=settings.embedding_cooldown_seconds,
            )
        except Exception:  # noqa: BLE001 - semantic memory is optional
            logger.warning("Semantic memory unavailable; using lexical retrieval")
            self.embeddings = None

        self.conversations = ConversationService(factory)
        self.memories = MemoryService(
            factory,
            embeddings=self.embeddings,
            retrieval_mode=settings.memory_retrieval_mode,
        )
        self.profile = ProfileService(factory)
        self.maintenance = MemoryMaintenanceService(
            factory,
            embeddings=self.embeddings,
            batch_size=settings.embedding_batch_size,
        )
        # Built lazily: a CLI session that never opens the knowledge menu
        # should not scan the filesystem.
        self._knowledge_service: KnowledgeService | None = None
        self._knowledge_index: KnowledgeIndexService | None = None
        self._knowledge_retriever: KnowledgeRetriever | None = None
        self._session_factory = factory

        self.chat = ChatService(
            conversations=self.conversations,
            session_factory=factory,
            memories=self.memories,
            profile=self.profile,
        )

    # -- chat ---------------------------------------------------------------

    async def _stream_turn(self, conversation_id: uuid.UUID, message: str) -> None:
        print("\nBhishma: ", end="", flush=True)
        printed = False
        try:
            async for delta in self.chat.stream(conversation_id, message):
                print(delta, end="", flush=True)
                printed = True
        except BhishmaError as exc:
            print(f"\n[Bhishma] {exc.user_message}")
            logger.debug("detail: %s", exc.detail)
            return
        except Exception as exc:  # last-resort net: never show a traceback
            error = translate_provider_error(exc)
            print(f"\n[Bhishma] {error.user_message}")
            logger.debug("detail: %s", error.detail)
            return

        if not printed:
            print("(no response text was returned)", end="")
        print("\n")

        # `--debug` has always announced per-turn diagnostics; until now
        # nothing printed them. Counts, source paths and headings only — never
        # a memory, a summary or a passage from the user's documents.
        if self.debug and self.chat.last_diagnostics is not None:
            print(self.chat.last_diagnostics.render_debug())
            print()

    async def chat_loop(self, conversation: ConversationSummary) -> None:
        print(f"\n{RULE}")
        print(f"  {conversation.title}")
        print(f"  {RULE}")

        if conversation.message_count:
            recent = await self.conversations.transcript(conversation.id, limit=4)
            if recent:
                print("\n  ...continuing from:")
                for role, content in recent:
                    speaker = "You" if role == "user" else "Bhishma"
                    snippet = " ".join(content.split())[:80]
                    print(f"    {speaker}: {snippet}{'...' if len(content) > 80 else ''}")

        print("\n  Type '/menu' to go back, 'exit' to quit.\n")

        while True:
            message = _prompt("You: ")
            if message is None or message.lower() in EXIT_WORDS:
                raise KeyboardInterrupt
            if message.lower() in BACK_WORDS:
                return
            if not message:
                continue
            await self._stream_turn(conversation.id, message)

    # -- menu actions -------------------------------------------------------

    async def new_conversation(self) -> None:
        summary = await self.conversations.create()
        print(f"\nNew conversation created: {summary.id}")
        await self.chat_loop(summary)

    async def continue_conversation(self) -> None:
        conversations = await self.conversations.list(limit=15)
        chosen = _choose(conversations, "open")
        if chosen is not None:
            await self.chat_loop(chosen)

    async def list_conversations(self) -> None:
        _print_conversations(await self.conversations.list(limit=25))

    async def delete_conversation(self) -> None:
        conversations = await self.conversations.list(limit=25)
        chosen = _choose(conversations, "delete")
        if chosen is None:
            return
        confirm = _prompt(f"Delete '{chosen.title}' and all its messages? [y/N]: ")
        if confirm and confirm.lower() in ("y", "yes"):
            await self.conversations.delete(chosen.id)
            print("Deleted.\n")
        else:
            print("Cancelled.\n")

    async def view_conversation_context(self) -> None:
        """Show what Bhishma carries forward from a long conversation.

        Reads stored rows only: no model request, and it never summarises.
        """
        conversations = await self.conversations.list(limit=25)
        chosen = _choose(conversations, "inspect")
        if chosen is None:
            return

        maintenance = self.chat.maintenance
        print(f"\n{chosen.title}\n{RULE}")
        print(await maintenance.status(chosen.id))

        stored = await maintenance.load(chosen.id)
        if stored is not None:
            block = render_summary(stored.data)
            if block:
                print()
                print(block)

        facts = await maintenance.facts(chosen.id)
        if facts:
            print("\nConversation facts")
            for fact in facts:
                # A pinned fact goes into every turn regardless of the question.
                marker = "*" if fact.pinned else "-"
                print(f"  {marker} {fact.content}")
        print()

    async def rebuild_conversation_summary(self) -> None:
        """Discard a conversation's summary and build it again.

        For after a prompt or schema change, when the stored summary is the
        product of rules that no longer apply. It costs one model request per
        checkpoint needed to catch up, so it asks first.
        """
        conversations = await self.conversations.list(limit=25)
        chosen = _choose(conversations, "re-summarise")
        if chosen is None:
            return

        maintenance = self.chat.maintenance
        if not maintenance.enabled:
            print("\nSummarisation is disabled (SUMMARY_PROVIDER).\n")
            return

        print(
            "\nThis discards the stored summary and rebuilds it from the raw"
            "\nmessages, costing one model request per checkpoint. The"
            "\nconversation itself is not touched."
        )
        confirm = _prompt(f"Rebuild the summary for '{chosen.title}'? [y/N]: ")
        if not confirm or confirm.lower() not in ("y", "yes"):
            print("Cancelled.\n")
            return

        before = maintenance.diagnostics.maintenance_requests
        outcome = await maintenance.rebuild(chosen.id)
        spent = maintenance.diagnostics.maintenance_requests - before

        if outcome.succeeded:
            print(f"\nRebuilt through message {outcome.covered_through}.")
        elif outcome.attempted:
            print(f"\nCould not rebuild: {outcome.reason}.")
        else:
            print("\nNothing long enough to summarise yet.")
        print(f"Summary requests used: {spent}\n")


    # -- memories (every operation below makes zero Gemini requests) ---------

    @staticmethod
    def _print_memories(memories: list[MemoryView], *, show_details: bool = False) -> None:
        if not memories:
            print("\nNothing stored yet.\n")
            return
        print()
        for index, memory in enumerate(memories, start=1):
            print(f"  [{index}] [{memory.category.value}] {memory.content}")
            if show_details:
                print(
                    f"        added {memory.created_at:%Y-%m-%d}"
                    f"  ·  source: {memory.source.value}"
                    f"  ·  used {memory.access_count}x"
                )
        print()

    async def view_memories(self) -> None:
        memories = await self.memories.list(limit=100)
        self._print_memories(memories, show_details=True)

    async def search_memories(self) -> None:
        query = _prompt("Search for: ")
        if not query:
            return
        # Local keyword search; no model call.
        self._print_memories(await self.memories.search(query, limit=20))

    async def add_memory(self) -> None:
        content = _prompt("What should Bhishma remember? ")
        if not content:
            return
        print("\n  Categories: " + ", ".join(c.value for c in MemoryCategory))
        raw_category = _prompt("Category [personal]: ") or "personal"
        try:
            category = MemoryCategory(raw_category)
        except ValueError:
            print(f"'{raw_category}' is not a valid category.\n")
            return

        decision = await self.memories.remember(
            MemoryCandidate(
                content=content, category=category, source=MemorySource.manual_profile
            )
        )
        messages = {
            MemoryAction.add: "Stored.",
            MemoryAction.update: "Stored, replacing the outdated version.",
            MemoryAction.duplicate: "Already known; nothing new stored.",
            MemoryAction.ignore: "Not stored.",
        }
        print(f"\n{messages[decision.action]}\n")

    async def edit_memory(self) -> None:
        memories = await self.memories.list(limit=100)
        chosen = self._choose_memory(memories, "edit")
        if chosen is None:
            return
        print(f"\nCurrent: {chosen.content}")
        content = _prompt("New text (blank to cancel): ")
        if not content:
            return
        await self.memories.update(chosen.id, content=content)
        print("Updated.\n")

    async def delete_memory(self) -> None:
        memories = await self.memories.list(limit=100)
        chosen = self._choose_memory(memories, "delete")
        if chosen is None:
            return
        confirm = _prompt(f"Permanently delete '{chosen.content}'? [y/N]: ")
        if confirm and confirm.lower() in ("y", "yes"):
            await self.memories.forget(chosen.id, hard=True)
            print("Deleted.\n")
        else:
            print("Cancelled.\n")

    async def clear_all_memories(self) -> None:
        count = await self.memories.count()
        print(
            f"\nThis erases all {count} stored memories and your profile."
            "\nYour conversation history is NOT affected."
        )
        confirm = _prompt("Type 'DELETE' to confirm: ")
        if confirm == "DELETE":
            removed = await self.memories.clear_all()
            print(f"Cleared {removed} memories and the profile.\n")
        else:
            print("Cancelled.\n")

    def _choose_memory(self, memories: list[MemoryView], action: str) -> MemoryView | None:
        self._print_memories(memories)
        if not memories:
            return None
        answer = _prompt(f"Number to {action} (blank to cancel): ")
        if not answer:
            return None
        if not answer.isdigit() or not 1 <= int(answer) <= len(memories):
            print("That is not one of the listed numbers.\n")
            return None
        return memories[int(answer) - 1]

    # -- maintenance --------------------------------------------------------

    async def memory_health(self) -> None:
        """A full picture of the store. Entirely local: no model request."""
        health = await self.maintenance.health()
        print()
        print(health.render())
        print()

    async def backfill_embeddings(self) -> None:
        if self.embeddings is None or not self.embeddings.enabled:
            print("\nSemantic memory is disabled (EMBEDDING_PROVIDER=none).\n")
            return

        health = await self.maintenance.health()
        pending = health.stale_or_missing
        if not pending:
            print("\nEvery active memory is already embedded.\n")
            return

        noun = "memory" if pending == 1 else "memories"
        print(
            f"\n{pending} {noun} need embedding "
            f"({self.embeddings.provider.info.model})."
            "\nThis makes embedding requests, which are counted separately "
            "from chat requests."
        )
        if _prompt("Continue? [y/N]: ").strip().lower() not in {"y", "yes"}:
            print("Cancelled.\n")
            return

        def show(done: int, total: int) -> None:
            print(f"  embedded {done}/{total}", end="\r", flush=True)

        report = await self.maintenance.backfill_embeddings(progress=show)
        print(f"\n{report.render()}")
        for error in report.errors:
            print(f"  {error}")
        print()

    async def reembed_all(self) -> None:
        """Re-embed everything, for a change of embedding model."""
        if self.embeddings is None or not self.embeddings.enabled:
            print("\nSemantic memory is disabled.\n")
            return
        print(
            "\nThis re-embeds every active memory, including ones already "
            "embedded.\nUse it after changing EMBEDDING_MODEL or "
            "EMBEDDING_DIMENSIONS: vectors from\ndifferent models are not "
            "comparable and have to be regenerated together."
        )
        if _prompt("Continue? [y/N]: ").strip().lower() not in {"y", "yes"}:
            print("Cancelled.\n")
            return
        report = await self.maintenance.backfill_embeddings(force=True)
        print(f"\n{report.render()}\n")

    async def find_duplicate_candidates(self) -> None:
        pairs = await self.maintenance.duplicate_candidates()
        if not pairs:
            print("\nNo duplicate candidates found.\n")
            return

        print(f"\n{len(pairs)} duplicate candidate(s):\n")
        for index, pair in enumerate(pairs, start=1):
            print(f"  [{index}] similarity {pair.similarity:.3f}  ({pair.reason})")
            print(f"      keep:      {pair.keep.content}")
            print(f"      duplicate: {pair.duplicate.content}")
        print()

        answer = _prompt("Consolidate a pair by number (blank to skip): ").strip()
        if not answer.isdigit() or not 1 <= int(answer) <= len(pairs):
            print("Nothing changed.\n")
            return
        chosen = pairs[int(answer) - 1]
        await self.maintenance.consolidate(chosen.keep.id, [chosen.duplicate.id])
        # Superseded rather than deleted, so the provenance stays inspectable.
        print("Consolidated. The duplicate is kept as superseded history.\n")

    async def find_archive_candidates(self) -> None:
        candidates = await self.maintenance.archive_candidates()
        if not candidates:
            print("\nNothing has aged out of relevance.\n")
            return

        print(f"\n{len(candidates)} archive candidate(s):\n")
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"  [{index}] relevance {candidate.relevance:.3f} "
                f"after {candidate.age_days:.0f} days"
            )
            print(f"      {candidate.memory.content}")
        print("\nArchiving keeps a memory but stops it being used in answers.")

        answer = _prompt("Archive by number (blank to skip): ").strip()
        if not answer.isdigit() or not 1 <= int(answer) <= len(candidates):
            print("Nothing changed.\n")
            return
        await self.maintenance.archive(candidates[int(answer) - 1].memory.id)
        print("Archived.\n")

    async def memory_maintenance_menu(self) -> None:
        actions = {
            "1": ("Memory health", self.memory_health),
            "2": ("Backfill embeddings", self.backfill_embeddings),
            "3": ("Re-embed all (model change)", self.reembed_all),
            "4": ("Find duplicate candidates", self.find_duplicate_candidates),
            "5": ("Find archive candidates", self.find_archive_candidates),
        }
        await self._submenu("Memory maintenance", actions)

    async def memories_menu(self) -> None:
        actions = {
            "1": ("View memories", self.view_memories),
            "2": ("Search memories", self.search_memories),
            "3": ("Add memory", self.add_memory),
            "4": ("Edit memory", self.edit_memory),
            "5": ("Delete memory", self.delete_memory),
            "6": ("Maintenance", self.memory_maintenance_menu),
            "7": ("Clear ALL memories", self.clear_all_memories),
        }
        await self._submenu("Memories", actions)

    # -- knowledge base (reads local files; zero Gemini requests) -----------

    def _knowledge(self) -> KnowledgeService:
        """Built on demand and cached, so the scan happens once per session."""
        if self._knowledge_service is None:
            self._knowledge_service = KnowledgeService(settings=self.settings)
        return self._knowledge_service

    def list_knowledge(self) -> None:
        """Every document Bhishma can see, grouped by category."""
        service = self._knowledge()
        if not service.exists:
            print(f"\nNo knowledge folder at {service.root}.")
            print("Create it and add Markdown files to build a knowledge base.\n")
            return

        result = service.load(refresh=True)
        print(f"\nKnowledge Base\n{RULE}")
        print(f"Found {result.files_discovered} Markdown document(s)")
        print(f"Loaded {result.files_loaded}")
        print(f"Skipped {result.files_skipped}")

        for category, documents in result.by_category().items():
            print(f"\n[{category}]")
            for document in documents:
                # The filename, never the document's contents: this is the
                # user's private writing and a listing has no business
                # printing it to a terminal.
                nested = document.relative_path.split("/", 1)[-1]
                print(f"  {nested}")

        if result.errors:
            print("\nNot loaded")
            for error in result.errors:
                print(f"  {error.describe()}")
        print()

    def inspect_knowledge(self) -> None:
        """Per-document metadata, still without printing any content."""
        service = self._knowledge()
        result = service.load(refresh=True)
        if not result.documents:
            print("\nNothing to inspect yet.\n")
            return

        print(f"\nKnowledge Base — details\n{RULE}")
        for document in result.documents:
            size = (
                f"{document.size_bytes} B"
                if document.size_bytes < 1024
                else f"{document.size_bytes / 1024:.1f} KB"
            )
            print(f"\nSource:   {document.relative_path}")
            print(f"Category: {document.category}")
            print(f"Size:     {size} · {document.line_count} lines")
            print(f"Hash:     {document.content_hash[:16]}...")

        print(f"\n{RULE}")
        total = result.total_bytes()
        print(f"{result.files_loaded} document(s), {total / 1024:.1f} KB total")
        print(f"Root: {service.root}\n")

    def validate_knowledge(self) -> None:
        """Report anything that would stop a document being usable."""
        service = self._knowledge()
        result = service.load(refresh=True)

        print(f"\nKnowledge Base — validation\n{RULE}")
        print(f"Root: {service.root}")
        print(result.render())

        if not service.exists:
            print("\nThe knowledge folder does not exist.\n")
            return

        if result.errors:
            print(f"\n{result.files_skipped} file(s) were not loaded:")
            for error in result.errors:
                print(f"  {error.describe()}")

        # Two documents with the same content are not an error, but they are
        # almost always an accident, and they would later produce duplicate
        # chunks competing for the same retrieval slot.
        seen: dict[str, list[str]] = {}
        for document in result.documents:
            seen.setdefault(document.content_hash, []).append(document.relative_path)
        duplicates = {
            digest: paths for digest, paths in seen.items() if len(paths) > 1
        }
        if duplicates:
            print("\nIdentical content in more than one file:")
            for paths in duplicates.values():
                print(f"  {', '.join(paths)}")

        # A very short document is not wrong either, but it is worth flagging:
        # it rarely carries enough context to be useful on its own.
        thin = [item for item in result.documents if len(item.content) < 200]
        if thin:
            print("\nVery short documents (may not be worth retrieving):")
            for document in thin:
                print(f"  {document.relative_path} ({len(document.content)} characters)")

        if result.ok and not duplicates and not thin:
            print("\nNothing to report. Every document loaded cleanly.")
        print()

    async def inspect_chunks(self) -> None:
        """Show how documents are split into retrievable sections.

        Metadata by default. A preview is offered explicitly, because a
        knowledge base is the user's personal writing and a listing should not
        print it to a terminal unasked.

        Async only because it also reports each chunk's embedding state (§33),
        which lives in the database. The chunking itself still awaits nothing.
        """
        service = self._knowledge()
        result = service.load_chunks(refresh=True)
        if not result.chunks:
            print("\nNothing to chunk yet.\n")
            return

        grouped = result.by_document()
        paths = list(grouped)

        print(f"\nKnowledge Base — chunks\n{RULE}")
        for index, path in enumerate(paths, start=1):
            chunks = grouped[path]
            tokens = sum(chunk.token_estimate for chunk in chunks)
            print(f"  [{index}] {path}  ({len(chunks)} chunks, {tokens} tokens)")
        print(f"  [{len(paths) + 1}] All documents")

        answer = _prompt("\nWhich document? (blank to cancel): ")
        if not answer or not answer.isdigit():
            return
        choice = int(answer)
        if not 1 <= choice <= len(paths) + 1:
            print("That is not one of the listed numbers.\n")
            return

        chosen = paths if choice == len(paths) + 1 else [paths[choice - 1]]
        preview = (_prompt("Show a short preview of each chunk? [y/N]: ") or "").lower()
        show_preview = preview in ("y", "yes")

        # Never fatal: chunking is a filesystem operation and must still be
        # inspectable when the index has never been synced or the database is
        # unavailable.
        try:
            states = await self._index().embedding_states()
        except Exception:  # noqa: BLE001 - the listing is the point, not the index
            logger.debug("Embedding state unavailable", exc_info=True)
            states = {}

        for path in chosen:
            print(f"\n{path}\n{RULE}")
            for chunk in grouped[path]:
                state = states.get(chunk.chunk_id)
                print(f"\nChunk {chunk.chunk_index}")
                print(f"Section: {chunk.heading_trail or '(no heading)'}")
                print(f"Lines:   {chunk.start_line}-{chunk.end_line}")
                print(f"Tokens:  {chunk.token_estimate}")
                print(f"ID:      {chunk.chunk_id[:16]}...")
                print(f"Hash:    {chunk.chunk_hash[:12]}...")
                if state is None:
                    print("Embedded: not indexed")
                elif not state["embedded"]:
                    print("Embedded: no")
                else:
                    freshness = "" if state["current"] else " (stale — re-sync)"
                    print(f"Embedded: yes{freshness}")
                    print(f"Model:    {state['model']} ({state['dimensions']}d)")
                if chunk.is_split:
                    print("Note:    part of a split section")
                if chunk.is_oversized:
                    print("Note:    contains an oversized atomic block")
                if show_preview:
                    print(f"Preview: {chunk.preview()}")

        stats = result.token_stats()
        print(f"\n{RULE}")
        print(
            f"{result.total_chunks} chunk(s) across {result.documents_loaded} document(s)"
        )
        print(
            f"Tokens: {stats['min']} min, {stats['max']} max, "
            f"{stats['average']} average, {stats['total']} total"
        )
        if result.chunk_errors:
            print("\nChunking notes")
            for error in result.chunk_errors:
                print(f"  {error.describe()}")
        print()

    # -- knowledge index (the only place that spends embedding quota) -------

    def _index(self) -> KnowledgeIndexService:
        """Built on demand, sharing the knowledge scan cache with the menu."""
        if self._knowledge_index is None:
            self._knowledge_index = KnowledgeIndexService(
                self._session_factory,
                knowledge=self._knowledge(),
                settings=self.settings,
            )
        return self._knowledge_index

    async def sync_index(self) -> None:
        """Bring the index in step with `data/`, after showing the cost.

        A dry run always comes first. This is the one command in Bhishma that
        spends embedding quota, and a person should see how many requests it
        intends to make before it makes them.
        """
        index = self._index()
        print("\nChecking what has changed…")
        plan = await index.sync(dry_run=True)
        print(f"\n{plan.render()}\n")

        if plan.embeddings_required == 0 and not plan.changed:
            print("The index is already up to date. Nothing to do.\n")
            return

        if plan.embeddings_required and not index.embeddings_enabled:
            print(
                "Embeddings are disabled (EMBEDDING_PROVIDER=none). Documents "
                "and chunks will be indexed without vectors.\n"
            )

        answer = (_prompt("Apply these changes? [y/N]: ") or "").lower()
        if answer not in ("y", "yes"):
            print("Nothing was changed.\n")
            return

        result = await index.sync()
        print(f"\n{result.render()}\n")
        for failure in result.failures:
            print(f"  {failure}")
        if result.failures:
            print("\nRun sync again to retry; no source file needs editing.\n")

    async def index_status(self) -> None:
        status = await self._index().status()
        print(f"\n{status.render()}\n")
        if status.missing_embeddings:
            print("Run 'Sync index' to embed the missing chunks.\n")

    async def rebuild_embeddings(self) -> None:
        """Regenerate every vector, keeping the documents and chunks (§29).

        Separate from a full rebuild because it answers a different question:
        the model changed, the writing did not.
        """
        index = self._index()
        chunks = (await index.status()).chunks
        if not chunks:
            print("\nNothing is indexed yet. Run 'Sync index' first.\n")
            return

        print(f"\nThis will re-embed all {chunks} chunk(s) and spend quota.")
        answer = (_prompt("Continue? [y/N]: ") or "").lower()
        if answer not in ("y", "yes"):
            print("Nothing was changed.\n")
            return

        result = await index.reembed()
        print(f"\n{result.render()}\n")
        for failure in result.failures:
            print(f"  {failure}")

    # -- knowledge search ---------------------------------------------------

    def _retriever(self) -> KnowledgeRetriever:
        """Built once, so the query-vector cache survives across searches."""
        if self._knowledge_retriever is None:
            self._knowledge_retriever = KnowledgeRetriever(
                self._session_factory, settings=self.settings
            )
        return self._knowledge_retriever

    async def search_knowledge(self) -> None:
        """Rank knowledge chunks against a query. Answers nothing.

        Citations and scores only. The knowledge base is the user's own
        writing, and a search result list has no business printing it back —
        a preview is offered explicitly, as with chunk inspection.
        """
        retriever = self._retriever()

        query = _prompt("\nQuery: ")
        if not query:
            return

        # §43: the mode that still works when the embedding quota is gone.
        print("\n  [1] Hybrid (semantic + lexical, one embedding request)")
        print("  [2] Lexical only (no API calls)")
        choice = (_prompt("Search mode [1]: ") or "1").strip()
        semantic = choice != "2"

        print("\nSearching...")
        try:
            results = await retriever.search(query, semantic=semantic)
        except BhishmaError as exc:
            print(f"\n{exc.user_message}\n")
            logger.debug("detail: %s", exc.detail)
            return

        diagnostics = retriever.last_diagnostics
        if not results:
            print("\nNothing in the knowledge base matches that.\n")
            if diagnostics.candidates_considered == 0:
                print("The index is empty. Run 'Sync index' first.\n")
            return

        print(f"\n{RULE}")
        for index, result in enumerate(results, start=1):
            lines = (
                f"   Lines: {result.start_line}-{result.end_line}"
                if result.start_line is not None
                else ""
            )
            print(f"\n{index}. {result.source_path}")
            print(f"   Section: {result.heading_trail or '(no heading)'}")
            print(f"   Score: {result.score:.3f}{lines}")
            if result.matched_identifiers:
                print(f"   Exact: {', '.join(result.matched_identifiers)}")

        # §42: the breakdown is what makes a surprising ranking explainable.
        if (_prompt("\nShow score breakdown? [y/N]: ") or "").lower() in ("y", "yes"):
            print()
            for index, result in enumerate(results, start=1):
                print(f"{index}. {result.breakdown()}")
            print(f"\n{diagnostics.render()}")

        if (_prompt("\nShow a short preview of each result? [y/N]: ") or "").lower() in (
            "y",
            "yes",
        ):
            print()
            for index, result in enumerate(results, start=1):
                flattened = " ".join(result.content.split())
                excerpt = (
                    flattened if len(flattened) <= 160 else flattened[:160].rstrip() + "…"
                )
                print(f"{index}. {excerpt}")
        print()

    async def knowledge_menu(self) -> None:
        await self._submenu(
            "Knowledge base",
            {
                "1": ("List documents", _sync(self.list_knowledge)),
                "2": ("Document details", _sync(self.inspect_knowledge)),
                "3": ("Validate knowledge base", _sync(self.validate_knowledge)),
                "4": ("Inspect chunks", self.inspect_chunks),
                "5": ("Sync index", self.sync_index),
                "6": ("Index status", self.index_status),
                "7": ("Rebuild embeddings", self.rebuild_embeddings),
                "8": ("Search knowledge", self.search_knowledge),
            },
        )


    # -- profile ------------------------------------------------------------

    async def view_profile(self) -> None:
        profile = await self.profile.get()
        print()
        for key, value in profile.items():
            print(f"  {key.replace('_', ' ').title():14} {value or '(not set)'}")
        print()

    async def edit_profile(self) -> None:
        current = await self.profile.get()
        updates: dict[str, str | None] = {}
        print("\n  Blank keeps the current value; '-' clears it.\n")
        for key, value in current.items():
            answer = _prompt(f"  {key.replace('_', ' ').title()} [{value or 'not set'}]: ")
            if answer == "-":
                updates[key] = None
            elif answer:
                updates[key] = answer
        if updates:
            await self.profile.update(**updates)
            print("\nProfile updated.\n")
        else:
            print("\nNo changes.\n")

    async def profile_menu(self) -> None:
        await self._submenu(
            "Profile",
            {"1": ("View profile", self.view_profile), "2": ("Edit profile", self.edit_profile)},
        )

    async def _submenu(self, title: str, actions: dict) -> None:
        back = str(len(actions) + 1)
        while True:
            print(f"\n{title}\n{RULE}")
            for key, (label, _) in actions.items():
                print(f"  [{key}] {label}")
            print(f"  [{back}] Back")

            choice = _prompt("\n> ")
            if choice is None or choice == back or choice.lower() in EXIT_WORDS:
                return
            action = actions.get(choice)
            if action is None:
                print(f"Please choose 1-{back}.")
                continue
            try:
                await action[1]()
            except BhishmaError as exc:
                print(f"\n[Bhishma] {exc.user_message}\n")

    async def conversations_menu(self) -> None:
        await self._submenu(
            "Conversations",
            {
                "1": ("List conversations", self.list_conversations),
                "2": ("Conversation context", self.view_conversation_context),
                "3": ("Rebuild conversation summary", self.rebuild_conversation_summary),
                "4": ("Delete conversation", self.delete_conversation),
            },
        )

    async def menu(self) -> None:
        actions = {
            "1": ("New conversation", self.new_conversation),
            "2": ("Continue conversation", self.continue_conversation),
            "3": ("Conversations", self.conversations_menu),
            "4": ("Memories", self.memories_menu),
            "5": ("Knowledge base", self.knowledge_menu),
            "6": ("Profile", self.profile_menu),
        }
        while True:
            print(f"\nBhishma\n{RULE}")
            for key, (label, _) in actions.items():
                print(f"  [{key}] {label}")
            print("  [7] Exit")

            choice = _prompt("\n> ")
            if choice is None or choice == "7" or choice.lower() in EXIT_WORDS:
                return
            action = actions.get(choice)
            if action is None:
                print("Please choose 1-7.")
                continue
            try:
                await action[1]()
            except BhishmaError as exc:
                print(f"\n[Bhishma] {exc.user_message}\n")
                logger.debug("detail: %s", exc.detail)


async def _run_one_shot(cli: BhishmaCLI, message: str) -> int:
    summary = await cli.conversations.create()
    await cli._stream_turn(summary.id, message)
    print(f"(saved to conversation {summary.id})")
    return 0


async def main() -> int:
    _force_utf8_output()

    arguments = [a for a in sys.argv[1:]]
    debug = bool(DEBUG_FLAGS & set(arguments)) or os.getenv("BHISHMA_DEBUG") == "1"
    arguments = [a for a in arguments if a not in DEBUG_FLAGS]

    try:
        settings = get_settings()
    except Exception as exc:
        print(f"[config] {exc}")
        return 2

    _configure_logging(settings)

    try:
        await init_database()
    except BhishmaError as exc:
        print(f"[Bhishma] {exc.user_message}")
        return 2

    if not await healthcheck():
        print("[Bhishma] The local database is not responding. Check the data/ folder.")
        return 2

    cli = BhishmaCLI(settings, debug=debug)
    if debug:
        print("[debug mode: showing per-turn diagnostics]")
    try:
        one_shot = " ".join(arguments).strip()
        if one_shot:
            return await _run_one_shot(cli, one_shot)
        await cli.menu()
    except KeyboardInterrupt:
        pass
    finally:
        print("\nGoodbye.")
        await dispose_engine()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
