"""Engine, session factory and schema initialisation.

Single place that owns the database connection. `Base.metadata.create_all` is
called from exactly one function here and nowhere else in the application.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.database.base import Base
from app.exceptions import BhishmaError, DatabaseError

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _configure_sqlite(engine: AsyncEngine) -> None:
    """SQLite needs two pragmas set per connection.

    * `foreign_keys=ON` — SQLite ignores foreign keys entirely without it, so
      ON DELETE CASCADE would silently not happen.
    * `journal_mode=WAL` — lets a reader (listing conversations) run while a
      writer (an in-flight chat turn) holds the write lock.
    """

    @event.listens_for(engine.sync_engine, "connect")
    def _set_pragmas(dbapi_connection, _connection_record):  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()


def create_engine(settings: Settings | None = None, *, url: str | None = None) -> AsyncEngine:
    """Build an engine. Tests pass an explicit in-memory URL."""
    settings = settings or get_settings()
    database_url = url or settings.database_url

    kwargs: dict = {"echo": False, "future": True}
    if database_url.startswith("sqlite"):
        if ":memory:" in database_url:
            # One shared connection, or each session would get its own empty database.
            kwargs["poolclass"] = StaticPool
            kwargs["connect_args"] = {"check_same_thread": False}
        else:
            _ensure_parent_directory(database_url)

    engine = create_async_engine(database_url, **kwargs)
    if database_url.startswith("sqlite"):
        _configure_sqlite(engine)
    return engine


def _ensure_parent_directory(database_url: str) -> None:
    """`data/` may not exist on a fresh clone; SQLite will not create it."""
    path_part = database_url.split("///", 1)[-1]
    if path_part and path_part != ":memory:":
        Path(path_part).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def get_engine(settings: Settings | None = None) -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_engine(settings)
    return _engine


def get_session_factory(settings: Settings | None = None) -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(settings),
            expire_on_commit=False,  # objects stay usable after commit
            autoflush=False,
        )
    return _session_factory


async def init_database(engine: AsyncEngine | None = None) -> None:
    """Create tables if absent.

    Fine for local SQLite. Once Alembic migrations exist, production runs
    `alembic upgrade head` instead and this stays a development convenience.
    """
    engine = engine or get_engine()
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
    except Exception as exc:  # pragma: no cover - environment failure
        raise DatabaseError(detail=str(exc)) from exc
    logger.debug("Database schema ensured")


async def dispose_engine() -> None:
    """Close pooled connections. Call on shutdown so SQLite releases its file."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession] | None = None,
) -> AsyncIterator[AsyncSession]:
    """Transactional scope: commit on success, roll back on any error.

    Database failures are translated here so callers never see raw SQLAlchemy
    exceptions.
    """
    factory = factory or get_session_factory()
    session = factory()
    try:
        yield session
        await session.commit()
    except BhishmaError:
        # Domain errors (not found, invalid input) are already meaningful;
        # wrapping them as DatabaseError would misreport the cause.
        await session.rollback()
        raise
    except Exception as exc:
        await session.rollback()
        logger.exception("Database operation failed")
        raise DatabaseError(detail=str(exc)) from exc
    finally:
        await session.close()


async def healthcheck(engine: AsyncEngine | None = None) -> bool:
    """Cheap connectivity probe used by the CLI before showing the menu."""
    try:
        engine = engine or get_engine()
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True
    except Exception:
        logger.exception("Database healthcheck failed")
        return False
