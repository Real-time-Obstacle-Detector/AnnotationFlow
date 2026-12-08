"""UTC time helpers. The database stores timezone-aware UTC; the API renders ISO 8601 with `Z`."""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def iso_z(value: datetime | None) -> str | None:
    """Format a datetime as ISO 8601 UTC with a trailing `Z`, or return `None`."""
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(UTC)
    return value.replace(tzinfo=None).isoformat(timespec="milliseconds") + "Z"


def db_timestamp(value: datetime | None = None) -> str:
    """Return the text form SQLAlchemy uses for SQLite datetimes (for raw SQL inserts)."""
    value = value or utcnow()
    if value.tzinfo is not None:
        value = value.astimezone(UTC).replace(tzinfo=None)
    return value.isoformat(sep=" ", timespec="microseconds")
