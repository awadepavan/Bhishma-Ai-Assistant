from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import set_tracing_disabled  # noqa: E402

from app.config import Settings  # noqa: E402

# Tracing uploads to OpenAI and needs an OpenAI key; irrelevant and noisy here.
set_tracing_disabled(True)


def make_settings(**overrides) -> Settings:
    """Settings built in isolation from any real .env file."""
    defaults = {
        "llm_provider": "gemini",
        "gemini_api_key": "test-key-1234",
        "gemini_model": "gemini-test",
        # Deterministic and offline. A test that summarises must never be able
        # to reach a provider by accident, and defaulting this to "provider"
        # would make that one forgotten override away.
        "summary_provider": "fake",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def settings() -> Settings:
    return make_settings()


# ---------------------------------------------------------------------------
# Database fixtures
#
# Every test gets its own SQLite *file* under tmp_path rather than an in-memory
# database. That is deliberate: the persistence tests must be able to close one
# engine entirely and open a second one against the same bytes on disk, which
# an in-memory database cannot express.
# ---------------------------------------------------------------------------

import os  # noqa: E402
import uuid  # noqa: E402

import pytest_asyncio  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker  # noqa: E402

from app.database.database import create_engine, init_database  # noqa: E402


def _sqlite_url(path) -> str:
    return f"sqlite+aiosqlite:///{path.as_posix()}"


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "bhishma_test.db"


@pytest_asyncio.fixture
async def engine(db_path):
    engine = create_engine(url=_sqlite_url(db_path))
    await init_database(engine)
    yield engine
    await engine.dispose()


@pytest.fixture
def factory(engine) -> async_sessionmaker:
    return async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


@pytest_asyncio.fixture
async def conversation_id(factory) -> uuid.UUID:
    """An existing, empty conversation."""
    from app.services.conversation_service import ConversationService

    summary = await ConversationService(factory).create()
    return summary.id


# --- SDK item builders -----------------------------------------------------
# Shapes taken from real Agents SDK session items, not invented.

def user_item(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant_item(text: str) -> dict:
    return {
        "id": f"msg_{uuid.uuid4().hex[:12]}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def function_call_item(name: str, call_id: str, arguments: str = "{}") -> dict:
    """Note: no `role` key at all — this is why messages.role is nullable."""
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments}


def function_output_item(call_id: str, output: str) -> dict:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def pytest_collection_modifyitems(config, items):
    """Skip live tests unless explicitly enabled, so `pytest` costs zero quota."""
    if os.getenv("RUN_LIVE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set RUN_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


# --- semantic memory fixtures ----------------------------------------------
# Every one of these is offline. The fake provider is deterministic, so a
# semantic test that passes today passes tomorrow for the same reason.

@pytest.fixture
def fake_embeddings():
    """An EmbeddingService backed by the deterministic fake provider."""
    from app.memory.embeddings.provider import FakeEmbeddingProvider
    from app.memory.embeddings.service import EmbeddingService

    return EmbeddingService(FakeEmbeddingProvider(), batch_size=4)


@pytest.fixture
def failing_embeddings():
    """A provider that always fails, for verifying lexical fallback."""
    from app.exceptions import NetworkError
    from app.memory.embeddings.provider import EmbeddingModelInfo
    from app.memory.embeddings.service import EmbeddingService

    class _Failing:
        def __init__(self) -> None:
            self.info = EmbeddingModelInfo("fake", "failing", 8, 0.0, 1.0)
            self.attempts = 0

        async def embed(self, texts):
            self.attempts += 1
            raise NetworkError("embedding provider is unreachable")

    return EmbeddingService(_Failing(), batch_size=4)


@pytest.fixture
def quota_exhausted_embeddings():
    """A provider that reports quota exhaustion, for cooldown behaviour."""
    from app.exceptions import QuotaExceededError
    from app.memory.embeddings.provider import EmbeddingModelInfo
    from app.memory.embeddings.service import EmbeddingService

    class _OutOfQuota:
        def __init__(self) -> None:
            self.info = EmbeddingModelInfo("fake", "quota", 8, 0.0, 1.0)
            self.attempts = 0

        async def embed(self, texts):
            self.attempts += 1
            raise QuotaExceededError("out of embedding quota")

    return EmbeddingService(_OutOfQuota(), batch_size=4, cooldown_seconds=600.0)


# --- conversation intelligence fixtures ------------------------------------
# All offline. The fake summariser reads the transcript with regular
# expressions, so a summarisation test passes tomorrow for the same reason it
# passes today.

@pytest.fixture
def fake_summariser():
    from app.conversation.fake_summariser import FakeSummariser

    return FakeSummariser()


@pytest.fixture
def broken_summariser():
    """Returns unparseable output, for the rollback path."""
    from app.conversation.fake_summariser import BrokenSummariser

    return BrokenSummariser()


@pytest.fixture
def failing_summariser():
    """Raises the way an unreachable or out-of-quota provider does."""
    from app.conversation.fake_summariser import FailingSummariser

    return FailingSummariser()


@pytest.fixture
def maintenance_settings():
    """Thresholds low enough that a test conversation reaches a checkpoint."""
    return make_settings(
        summary_provider="fake",
        summary_trigger_tokens=300,
        summary_keep_recent_messages=6,
        max_history_tokens=1200,
        max_model_context_estimate=4000,
    )
