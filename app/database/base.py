"""Declarative base and shared column conventions.

Types are chosen for portability: `sa.Uuid` becomes a native UUID on
PostgreSQL and a CHAR on SQLite, and every timestamp is timezone-aware, so the
move off SQLite is a URL change rather than a schema rewrite.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """Timezone-aware UTC now. Never use naive datetimes in this project."""
    return datetime.now(timezone.utc)


def new_uuid() -> uuid.UUID:
    return uuid.uuid4()


class UtcDateTime(sa.types.TypeDecorator):
    """A timestamp that is always timezone-aware UTC, on every backend.

    SQLite has no native timestamp type and silently discards tzinfo, so a
    freshly created object would be aware while the same row read back is
    naive — and comparing the two raises TypeError. This normalises both
    directions: everything is converted to UTC on write and re-attached to UTC
    on read. On PostgreSQL it is a plain TIMESTAMPTZ.
    """

    impl = sa.DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    """Base for every ORM model.

    A shared naming convention keeps constraint names stable, which is what
    lets Alembic autogenerate clean migrations later.
    """

    metadata = sa.MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class TimestampMixin:
    """created_at / updated_at maintained in Python, not by the database.

    Python-side defaults behave identically on SQLite and PostgreSQL, whereas
    server-side `func.now()` differs in precision and timezone handling.
    """

    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime, default=utcnow, onupdate=utcnow, nullable=False
    )
