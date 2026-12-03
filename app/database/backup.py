"""Safe SQLite backups.

This module exists because of a mistake made in Phase 8. Backing up the
database before a migration, I copied `data/bhishma.db` with a plain file copy.
The database runs in WAL mode, so recent commits were sitting in
`bhishma.db-wal` and not yet in the main file. Restoring that copy rolled the
development database back and lost real rows.

The rule, stated once so it is not re-derived under pressure:

    **Never copy a SQLite database file by itself.** Either use the backup
    API, which reads a consistent snapshot including everything in the WAL,
    or checkpoint the WAL into the main file and copy all three files
    together.

`backup_database` below does the first, which is the one that cannot be got
half right. `sqlite3.Connection.backup()` coordinates with any writers, copies
page by page, and produces a file that opens cleanly on its own.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path

from app.config import Settings, get_settings
from app.exceptions import BhishmaError

logger = logging.getLogger(__name__)

SQLITE_PREFIXES = ("sqlite+aiosqlite:///", "sqlite:///")

# Files SQLite keeps alongside the main database in WAL mode. Listed here so
# the "why a plain copy is unsafe" check has something concrete to look at.
SIDECAR_SUFFIXES = ("-wal", "-shm")


class BackupError(BhishmaError):
    user_message = "The database backup could not be created."
    status_code = 500


def database_path(settings: Settings | None = None) -> Path | None:
    """The file a SQLite database URL points at, or None for other engines."""
    url = (settings or get_settings()).database_url
    for prefix in SQLITE_PREFIXES:
        if url.startswith(prefix):
            location = url[len(prefix) :]
            if location in {":memory:", ""}:
                return None
            return Path(location).resolve()
    return None


def has_pending_wal(path: Path) -> bool:
    """Whether a write-ahead log exists with data not yet in the main file.

    The condition that made the Phase 8 copy lossy. Useful in its own right:
    it turns "a plain copy might be unsafe" into something a test can assert.
    """
    wal = path.with_name(path.name + "-wal")
    return wal.exists() and wal.stat().st_size > 0


def backup_database(
    destination: str | Path | None = None,
    *,
    settings: Settings | None = None,
    source: str | Path | None = None,
) -> Path:
    """Copy the database to `destination` using SQLite's backup API.

    Safe while the application is running: the backup API takes a consistent
    snapshot rather than a smear of whatever was on disk at the moment of the
    read, and it includes committed data still living in the WAL.
    """
    settings = settings or get_settings()
    origin = Path(source).resolve() if source is not None else database_path(settings)
    if origin is None:
        raise BackupError(
            "Only SQLite databases can be backed up this way.",
            detail="use the server's own tooling for PostgreSQL",
        )
    if not origin.exists():
        raise BackupError("There is no database file to back up.", detail=str(origin))

    target = Path(destination) if destination is not None else _timestamped(origin)
    target.parent.mkdir(parents=True, exist_ok=True)

    pending = has_pending_wal(origin)
    connection = sqlite3.connect(f"file:{origin.as_posix()}?mode=ro", uri=True)
    try:
        copy = sqlite3.connect(str(target))
        try:
            connection.backup(copy)
        finally:
            copy.close()
    except sqlite3.Error as exc:
        raise BackupError(detail=str(exc)) from exc
    finally:
        connection.close()

    logger.info(
        "Backed up %s to %s (write-ahead log %s)",
        origin.name,
        target,
        "had pending data" if pending else "was empty",
    )
    return target


def _timestamped(origin: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return origin.with_name(f"{origin.stem}-backup-{stamp}{origin.suffix}")
