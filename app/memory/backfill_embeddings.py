"""Embed memories that have no current vector.

    python -m app.memory.backfill_embeddings [--all] [--force] [--limit N]

Explicitly a command, never something the application does at startup. A
freshly configured install can have hundreds of memories, and quietly turning
`uvicorn app.main:app` into hundreds of embedding requests is exactly the kind
of surprise a free tier cannot absorb.

Safe to interrupt and re-run: what needs embedding is derived from the stored
content hash each time, so a run that stops halfway simply continues.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from app.config import get_settings
from app.database.database import dispose_engine, get_session_factory
from app.memory.embeddings.provider import build_embedding_provider
from app.memory.embeddings.service import EmbeddingService
from app.memory.maintenance import MemoryMaintenanceService

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m app.memory.backfill_embeddings",
        description="Create or refresh embeddings for stored memories.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="include_inactive",
        help="Include superseded, archived and inactive memories (default: active only).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed everything, even memories already current. "
        "Use after changing EMBEDDING_MODEL or EMBEDDING_DIMENSIONS.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Stop after N memories.")
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Report what would be embedded and exit without making requests.",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    factory = get_session_factory(settings)

    try:
        provider = build_embedding_provider(settings)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        print(f"Cannot start: {exc}")
        return 2

    embeddings = EmbeddingService(
        provider,
        batch_size=settings.embedding_batch_size,
        cooldown_seconds=settings.embedding_cooldown_seconds,
    )
    if not embeddings.enabled:
        print("Semantic memory is disabled (EMBEDDING_PROVIDER=none). Nothing to do.")
        return 0

    maintenance = MemoryMaintenanceService(
        factory, embeddings=embeddings, batch_size=settings.embedding_batch_size
    )

    try:
        health = await maintenance.health()
        print(health.render())

        if args.status_only:
            return 0
        if not args.force and not health.stale_or_missing:
            print("\nEverything is already embedded.")
            return 0

        print(
            f"\nEmbedding with {provider.info.model} "
            f"({provider.info.dimensions} dimensions), "
            f"batches of {settings.embedding_batch_size}."
        )

        def progress(done: int, total: int) -> None:
            print(f"  {done}/{total}", end="\r", flush=True)

        report = await maintenance.backfill_embeddings(
            include_inactive=args.include_inactive,
            force=args.force,
            limit=args.limit,
            progress=progress,
        )
        print(f"\n{report.render()}")
        for error in report.errors:
            print(f"  {error}")
        return 1 if report.failed else 0
    finally:
        await dispose_engine()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=get_settings().log_level)
    return asyncio.run(_run(_parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
