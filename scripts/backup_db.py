"""Back up the Bhishma database safely.

    python scripts/backup_db.py [destination]

Use this — not `cp`, not `copy`, not File Explorer. The database runs in WAL
mode, so the main `.db` file on its own can be missing recently committed
rows; copying it alone is how Phase 8 lost a day of conversation history.
See app/database/backup.py for the full account.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.database.backup import (  # noqa: E402
    BackupError,
    backup_database,
    database_path,
    has_pending_wal,
)


def main() -> int:
    settings = get_settings()
    origin = database_path(settings)
    if origin is None:
        print("DATABASE_URL does not point at a SQLite file; nothing to do.")
        return 1

    destination = sys.argv[1] if len(sys.argv) > 1 else None
    pending = origin.exists() and has_pending_wal(origin)

    try:
        target = backup_database(destination, settings=settings)
    except BackupError as error:
        print(f"Backup failed: {error.user_message}")
        if error.detail:
            print(f"  {error.detail}")
        return 1

    size = target.stat().st_size
    print(f"Backed up {origin.name} -> {target}")
    print(f"  {size:,} bytes")
    if pending:
        print("  The write-ahead log held uncommitted-to-main-file data.")
        print("  A plain file copy would have lost it. This backup did not.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
