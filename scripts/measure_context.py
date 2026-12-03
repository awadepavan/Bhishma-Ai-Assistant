"""Measure what conversation intelligence actually saves.

    python scripts/measure_context.py [message_count]

Builds a synthetic conversation in a throwaway database, then reports what a
turn at the end of it would send to the model — before and after the Phase 9
policy. Makes **no external request of any kind**: the summariser is the
deterministic offline one, and no chat model is involved.

The comparison is the honest one. "Before" is the Phase 8 behaviour — the
newest messages that fit a token budget, with everything older simply gone.
"After" is the same budget spent on a summary, conversation facts and a
smaller raw window.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.ext.asyncio import async_sessionmaker  # noqa: E402

from app.config import Settings  # noqa: E402
from app.conversation.budget import text_tokens  # noqa: E402
from app.conversation.context_builder import ConversationContextBuilder  # noqa: E402
from app.conversation.fake_summariser import FakeSummariser  # noqa: E402
from app.conversation.maintenance import ConversationMaintenanceService  # noqa: E402
from app.database.database import create_engine, init_database  # noqa: E402
from app.database.repositories.messages import MessageRepository  # noqa: E402
from app.services.conversation_service import ConversationService  # noqa: E402
from app.sessions.database_session import DatabaseSession  # noqa: E402
from app.sessions.windowing import TokenBudgetWindow, estimate_tokens  # noqa: E402

# The detail the whole exercise is about: said once, at the very start, and
# needed again at the very end.
OPENING = "Our project codename is Falcon and the property ID is 35658."


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key="not-used-offline",
        summary_provider="fake",
        # Production defaults, so the numbers mean something.
        summary_trigger_tokens=4500,
        summary_keep_recent_messages=20,
        max_history_tokens=6000,
        max_history_messages=40,
        max_model_context_estimate=12000,
    )


async def _build_conversation(factory, count: int) -> uuid.UUID:
    conversation = await ConversationService(factory).create()
    session = DatabaseSession(conversation.id, session_factory=factory)

    await session.add_items(
        [
            {"role": "user", "content": OPENING},
            {"role": "assistant", "content": "Noted: Falcon, property 35658."},
        ]
    )
    body = " ".join(["padding"] * 40)
    for index in range((count - 2) // 2):
        await session.add_items(
            [
                {"role": "user", "content": f"Question {index} about the build. {body}"},
                {"role": "assistant", "content": f"Answer {index}. {body}"},
            ]
        )
    return conversation.id


async def measure(count: int) -> None:
    settings = _settings()

    with tempfile.TemporaryDirectory() as workspace:
        path = Path(workspace) / "measure.db"
        engine = create_engine(url=f"sqlite+aiosqlite:///{path.as_posix()}")
        await init_database(engine)
        factory = async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)

        try:
            conversation_id = await _build_conversation(factory, count)

            async with factory() as session:
                rows = await MessageRepository(session).list_items(conversation_id)
            stored = len(rows)
            items = [row.raw_item for row in rows]
            total_tokens = sum(estimate_tokens(item) for item in items)

            # --- before: recent window only --------------------------------
            before = TokenBudgetWindow(
                max_tokens=settings.max_history_tokens,
                max_items=settings.max_history_messages,
            ).select(items)
            before_tokens = sum(estimate_tokens(item) for item in before)
            before_has_opening = any(
                "Falcon" in str(item.get("content", "")) for item in before
            )

            # --- after: summary plus a smaller raw window -------------------
            summariser = FakeSummariser()
            maintenance = ConversationMaintenanceService(
                factory, summariser=summariser, settings=settings
            )
            builder = ConversationContextBuilder(
                factory, maintenance=maintenance, settings=settings
            )
            # Checkpoints catch up in bounded steps, as they would over several
            # turns of a real conversation.
            for _ in range(12):
                if not (await maintenance.maintain(conversation_id)).succeeded:
                    break

            built = await builder.build(conversation_id, "What is the property ID?")
            session = DatabaseSession(
                conversation_id,
                session_factory=factory,
                window=built.window,
                after_sequence=built.after_sequence,
            )
            after = await session.get_items()
            after_raw_tokens = sum(estimate_tokens(item) for item in after)
            summary_tokens = text_tokens(built.summary_block)
            facts_tokens = text_tokens(built.facts_block)
            after_total = after_raw_tokens + summary_tokens + facts_tokens

            everything = built.conversation_block() + "".join(
                str(item.get("content", "")) for item in after
            )

            _report(
                stored=stored,
                total_tokens=total_tokens,
                before=before,
                before_tokens=before_tokens,
                before_has_opening=before_has_opening,
                after=after,
                after_raw_tokens=after_raw_tokens,
                summary_tokens=summary_tokens,
                facts_tokens=facts_tokens,
                after_total=after_total,
                covered=built.summary_covered_through,
                facts_used=built.facts_used,
                checkpoints=summariser.calls,
                found_codename="Falcon" in everything,
                found_identifier="35658" in everything,
            )
        finally:
            await engine.dispose()


def _report(**data) -> None:
    rule = "-" * 66
    print(f"\nSynthetic conversation\n{rule}")
    print(f"  messages stored in the database   {data['stored']:>6}")
    print(f"  their full cost                   {data['total_tokens']:>6} tokens")

    print(f"\nBefore (recent window only)\n{rule}")
    print(f"  raw messages sent                 {len(data['before']):>6}")
    print(f"  context sent                      {data['before_tokens']:>6} tokens")
    print(
        f"  opening message available         "
        f"{'yes' if data['before_has_opening'] else 'NO':>6}"
    )

    print(f"\nAfter (summary + facts + recent window)\n{rule}")
    print(f"  raw messages sent                 {len(data['after']):>6}")
    print(f"  summary covers messages 1-        {data['covered']:>6}")
    print(f"  conversation facts injected       {data['facts_used']:>6}")
    print(f"  summary                           {data['summary_tokens']:>6} tokens")
    print(f"  conversation facts                {data['facts_tokens']:>6} tokens")
    print(f"  raw recent window                 {data['after_raw_tokens']:>6} tokens")
    print(f"  context sent                      {data['after_total']:>6} tokens")
    print(f"  summary checkpoints made          {data['checkpoints']:>6} requests")

    print(f"\nWhat survived\n{rule}")
    print(f"  project codename from message 1   {'yes' if data['found_codename'] else 'NO'}")
    print(f"  exact identifier from message 1   {'yes' if data['found_identifier'] else 'NO'}")

    kept = data["total_tokens"]
    print(f"\nSummary\n{rule}")
    print(
        f"  {data['stored']} stored messages ({kept} tokens) reduced to "
        f"{data['after_total']} tokens,"
    )
    print(
        f"  {100 - int(100 * data['after_total'] / max(1, kept))}% smaller than sending "
        f"the whole conversation."
    )
    if not data["before_has_opening"] and data["found_codename"]:
        print("  The opening message was outside the old window and is now recoverable.")
    print()


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    asyncio.run(measure(count))
