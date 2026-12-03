"""Database backup safety.

These tests exist because of a real incident. In Phase 8 I backed up
`data/bhishma.db` with a plain file copy before a migration. SQLite runs in
WAL mode here, so recent commits were in `bhishma.db-wal`; restoring the copy
rolled the development database back and lost rows.

The first test below reproduces that failure exactly, so the reason for the
rule is a fact the suite checks rather than a comment someone might delete.
"""

from __future__ import annotations

import shutil
import sqlite3

import pytest

from app.database.backup import (
    BackupError,
    backup_database,
    database_path,
    has_pending_wal,
)
from app.database.repositories.messages import MessageRepository
from app.services.conversation_service import ConversationService
from app.sessions.database_session import DatabaseSession
from tests.conftest import assistant_item, make_settings, user_item


async def _write_rows(factory, count: int):
    conversation = await ConversationService(factory).create()
    session = DatabaseSession(conversation.id, session_factory=factory)
    for index in range(count):
        await session.add_items(
            [user_item(f"question {index}"), assistant_item(f"answer {index}")]
        )
    return conversation.id


def _count_messages(path) -> int:
    """Rows visible in a database file read on its own.

    Returns -1 when the file does not even have the schema yet, which is what
    a plain copy of a young WAL-mode database actually looks like: not a
    slightly stale database, an empty one.
    """
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        return connection.execute("select count(*) from messages").fetchone()[0]
    except sqlite3.OperationalError:
        return -1
    finally:
        connection.close()


class TestTheMistakeThisPrevents:
    async def test_a_plain_file_copy_loses_data_in_wal_mode(
        self, factory, db_path, tmp_path
    ) -> None:
        """The Phase 8 failure, reproduced.

        Copying only the .db file leaves behind whatever is still in the
        write-ahead log — which, in an active database, is most of the recent
        writes.
        """
        await _write_rows(factory, 25)
        assert has_pending_wal(db_path), "test needs WAL data to be meaningful"

        naive = tmp_path / "naive-copy.db"
        shutil.copy(db_path, naive)

        assert _count_messages(naive) < _count_messages(db_path)

    async def test_the_backup_api_keeps_everything(
        self, factory, db_path, tmp_path
    ) -> None:
        """The same moment, done correctly."""
        await _write_rows(factory, 25)
        assert has_pending_wal(db_path)

        target = backup_database(
            tmp_path / "safe-copy.db", settings=make_settings(), source=db_path
        )

        assert _count_messages(target) == _count_messages(db_path)

    async def test_the_backup_opens_cleanly_on_its_own(
        self, factory, db_path, tmp_path
    ) -> None:
        """No sidecar files needed: a backup is one self-contained file."""
        await _write_rows(factory, 10)
        target = backup_database(
            tmp_path / "standalone.db", settings=make_settings(), source=db_path
        )

        assert not (tmp_path / "standalone.db-wal").exists()
        connection = sqlite3.connect(str(target))
        try:
            tables = {
                row[0]
                for row in connection.execute(
                    "select name from sqlite_master where type='table'"
                )
            }
        finally:
            connection.close()
        assert {"conversations", "messages", "memories"} <= tables


class TestBackupBehaviour:
    async def test_a_backup_taken_mid_write_is_consistent(
        self, factory, db_path, tmp_path
    ) -> None:
        """Safe to run against a live database, which is the usual case."""
        conversation_id = await _write_rows(factory, 10)
        target = backup_database(
            tmp_path / "midwrite.db", settings=make_settings(), source=db_path
        )

        # More writes after the snapshot must not appear in it.
        session = DatabaseSession(conversation_id, session_factory=factory)
        await session.add_items([user_item("written afterwards")])

        async with factory() as db:
            live = await MessageRepository(db).count(conversation_id)
        assert _count_messages(target) == live - 1

    def test_a_missing_database_is_reported_not_crashed(self, tmp_path) -> None:
        with pytest.raises(BackupError):
            backup_database(
                tmp_path / "out.db",
                settings=make_settings(),
                source=tmp_path / "does-not-exist.db",
            )

    def test_a_non_sqlite_url_is_refused(self, tmp_path) -> None:
        """PostgreSQL has its own tooling; pretending otherwise would be worse."""
        settings = make_settings(
            database_url="postgresql+asyncpg://user:pass@localhost/bhishma"
        )
        assert database_path(settings) is None
        with pytest.raises(BackupError):
            backup_database(tmp_path / "out.db", settings=settings)

    def test_a_sqlite_url_resolves_to_its_file(self) -> None:
        settings = make_settings(database_url="sqlite+aiosqlite:///./data/bhishma.db")
        path = database_path(settings)
        assert path is not None and path.name == "bhishma.db"

    async def test_a_default_destination_is_timestamped(
        self, factory, db_path
    ) -> None:
        await _write_rows(factory, 3)
        target = backup_database(settings=make_settings(), source=db_path)
        try:
            assert "-backup-" in target.name
            assert target.exists()
        finally:
            target.unlink(missing_ok=True)
