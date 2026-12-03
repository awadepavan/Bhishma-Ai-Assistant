"""The Step 4 migration, run end to end against representative data.

Alembic is invoked as a subprocess with `DATABASE_URL` pointing at a temporary
file. That is heavier than calling `command.upgrade()` in-process, and it is
what makes the test meaningful: `migrations/env.py` reads the URL from the
application settings, so an in-process run would either import a cached
`Settings` or need the environment monkeypatched into a shape the real command
never sees. This runs the same command a person would type.

The database under test is built by migrations, not by `create_all`, so the
migration chain is exercised as a chain rather than compared to a model file
that might have drifted from it.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Every table that existed before Step 4. If the migration disturbs any of
# them, the row counts below change and this test fails.
PRE_EXISTING = (
    "conversations",
    "messages",
    "memories",
    "memory_embeddings",
    "user_profiles",
    "conversation_summaries",
    "conversation_facts",
)

NEW_TABLES = ("knowledge_documents", "knowledge_chunks", "knowledge_embeddings")


def _alembic(command: list[str], database: Path) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment["DATABASE_URL"] = f"sqlite+aiosqlite:///{database.as_posix()}"
    # The migration must not depend on a working provider configuration.
    environment.setdefault("GEMINI_API_KEY", "migration-test-key")
    return subprocess.run(
        [sys.executable, "-m", "alembic", *command],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _run(command: list[str], database: Path) -> None:
    result = _alembic(command, database)
    assert result.returncode == 0, result.stderr or result.stdout


def _tables(database: Path) -> set[str]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    return {row[0] for row in rows}


def _counts(database: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with sqlite3.connect(database) as connection:
        for table in PRE_EXISTING:
            counts[table] = connection.execute(
                f"SELECT COUNT(*) FROM {table}"  # noqa: S608 - fixed table names
            ).fetchone()[0]
    return counts


def _seed(database: Path) -> None:
    """One row in every pre-existing table, with valid foreign keys.

    Deliberately hand-written SQL rather than the ORM: the point is to prove
    that data written by the *old* schema survives, and going through today's
    models would test the models instead.
    """
    now = datetime.now(timezone.utc).isoformat()
    user = str(uuid.UUID("00000000-0000-0000-0000-000000000001"))
    conversation = str(uuid.uuid4())
    message = str(uuid.uuid4())
    memory = str(uuid.uuid4())

    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(
            "INSERT INTO conversations (id, user_id, title, archived, created_at, updated_at) "
            "VALUES (?, ?, ?, 0, ?, ?)",
            (conversation, user, "Migration test", now, now),
        )
        connection.execute(
            "INSERT INTO messages "
            "(id, conversation_id, sequence_number, role, item_type, content, "
            " raw_item, created_at) "
            "VALUES (?, ?, 1, 'user', 'message', ?, ?, ?)",
            (message, conversation, "hello", '{"role": "user"}', now),
        )
        connection.execute(
            "INSERT INTO memories "
            "(id, user_id, content, normalized_content, category, source, status, "
            " importance, confidence, access_count, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'preference', 'explicit_user', 'active', 0.5, 0.9, 0, ?, ?)",
            (memory, user, "Prefers dark mode", "prefers dark mode", now, now),
        )
        connection.execute(
            "INSERT INTO memory_embeddings "
            "(id, memory_id, provider, model, dimensions, embedding, content_hash, "
            " created_at, updated_at) "
            "VALUES (?, ?, 'fake', 'fake-embedding-001', 4, ?, ?, ?, ?)",
            (str(uuid.uuid4()), memory, b"\x00" * 16, "a" * 64, now, now),
        )
        connection.execute(
            "INSERT INTO user_profiles (user_id, created_at, updated_at) "
            "VALUES (?, ?, ?)",
            (user, now, now),
        )
        connection.execute(
            "INSERT INTO conversation_summaries "
            "(id, conversation_id, schema_version, revision, data, overview, "
            " covered_through_sequence, source_message_count, "
            " created_at, updated_at) "
            "VALUES (?, ?, 1, 1, ?, ?, 1, 1, ?, ?)",
            (str(uuid.uuid4()), conversation, "{}", "an overview", now, now),
        )
        connection.execute(
            "INSERT INTO conversation_facts "
            "(id, conversation_id, content, normalized_content, kind, importance, "
            " pinned, first_seen_sequence, last_seen_sequence, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'other', 0.5, 0, 1, 1, ?, ?)",
            (str(uuid.uuid4()), conversation, "A fact", "a fact", now, now),
        )
        connection.commit()


@pytest.fixture
def migrated(tmp_path):
    """A database at the previous head, seeded with data from every table."""
    database = tmp_path / "migration.db"
    _run(["upgrade", "7cfde90ef448"], database)
    _seed(database)
    return database


@pytest.mark.slow
def test_upgrade_creates_the_knowledge_tables(migrated):
    _run(["upgrade", "head"], migrated)

    tables = _tables(migrated)
    for table in NEW_TABLES:
        assert table in tables


@pytest.mark.slow
def test_upgrade_preserves_every_existing_row(migrated):
    """§34: additive means additive."""
    before = _counts(migrated)

    _run(["upgrade", "head"], migrated)

    assert _counts(migrated) == before
    # Every pre-existing table actually holds something, so the equality
    # above is a real comparison rather than 0 == 0 seven times.
    assert all(count >= 1 for count in before.values())


@pytest.mark.slow
def test_upgrade_downgrade_upgrade_is_lossless(migrated):
    """§59: the round trip a real deployment might actually perform."""
    before = _counts(migrated)

    _run(["upgrade", "head"], migrated)
    _run(["downgrade", "-1"], migrated)

    # The knowledge tables are gone and nothing else moved.
    assert not (_tables(migrated) & set(NEW_TABLES))
    assert _counts(migrated) == before

    _run(["upgrade", "head"], migrated)

    assert set(NEW_TABLES) <= _tables(migrated)
    assert _counts(migrated) == before


@pytest.mark.slow
def test_the_knowledge_cascade_is_enforced(migrated):
    """§35: verify what SQLite actually does, not what the DDL says."""
    _run(["upgrade", "head"], migrated)

    document = str(uuid.uuid4())
    chunk = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(migrated) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(
            "INSERT INTO knowledge_documents "
            "(id, relative_path, filename, stem, category, content_hash, size_bytes, "
            " created_at, updated_at) "
            "VALUES (?, 'a/b.md', 'b.md', 'b', 'a', ?, 10, ?, ?)",
            (document, "a" * 64, now, now),
        )
        connection.execute(
            "INSERT INTO knowledge_chunks "
            "(id, chunk_id, document_id, chunk_index, heading_path, heading_trail, "
            " content, contextual_content, chunk_hash, document_hash, token_estimate, "
            " is_split, is_oversized, created_at, updated_at) "
            "VALUES (?, 'chunk-1', ?, 0, '[]', '', 'x', 'x', ?, ?, 1, 0, 0, ?, ?)",
            (chunk, document, "b" * 64, "a" * 64, now, now),
        )
        connection.execute(
            "INSERT INTO knowledge_embeddings "
            "(id, knowledge_chunk_id, provider, model, dimensions, embedding, "
            " content_hash, embedded_at, created_at, updated_at) "
            "VALUES (?, ?, 'fake', 'fake', 4, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), chunk, b"\x00" * 16, "b" * 64, now, now, now),
        )
        connection.execute("DELETE FROM knowledge_documents WHERE id = ?", (document,))
        connection.commit()

        assert connection.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0] == 0
        assert (
            connection.execute("SELECT COUNT(*) FROM knowledge_embeddings").fetchone()[0]
            == 0
        )


@pytest.mark.slow
def test_the_migration_runs_against_a_backup_of_the_real_database(tmp_path):
    """§59 and the Phase 8 rule: copy with the backup API, never file bytes.

    Skipped when there is no local database, so a fresh clone still passes.
    Nothing here touches the real file beyond opening it read-only.
    """
    from app.database.backup import backup_database, database_path

    origin = database_path()
    if origin is None or not origin.exists():
        pytest.skip("no local database to verify against")

    copy = tmp_path / "real-copy.db"
    backup_database(copy, source=origin)

    # A plain byte copy of a WAL database can arrive with no schema at all;
    # this asserts the backup did not.
    tables = _tables(copy)
    assert tables

    before = _counts_present(copy)

    if set(NEW_TABLES) <= tables:
        # A development database built by `init_database`'s `create_all`
        # rather than by migrations already has these tables, and Alembic
        # would refuse to create them again. What still matters is that the
        # two definitions agree — a migration that produced a different shape
        # from the models would be a real bug, and this is where it surfaces.
        reference = tmp_path / "reference.db"
        _run(["upgrade", "head"], reference)
        for table in NEW_TABLES:
            assert _columns(copy, table) == _columns(reference, table)
        return

    _run(["upgrade", "head"], copy)

    assert set(NEW_TABLES) <= _tables(copy)
    assert _counts_present(copy) == before

    # And the real database is untouched by any of it.
    assert origin.exists()


def _columns(database: Path, table: str) -> set[str]:
    with sqlite3.connect(database) as connection:
        return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _counts_present(database: Path) -> dict[str, int]:
    """Row counts for whichever pre-existing tables this database has."""
    tables = _tables(database)
    counts: dict[str, int] = {}
    with sqlite3.connect(database) as connection:
        for table in PRE_EXISTING:
            if table in tables:
                counts[table] = connection.execute(
                    f"SELECT COUNT(*) FROM {table}"  # noqa: S608 - fixed names
                ).fetchone()[0]
    return counts


def test_alembic_is_available():
    """A guard: the tests above are worthless if the command silently fails."""
    assert shutil.which(sys.executable)
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
