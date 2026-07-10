"""Async SQLite TTL cache for model data.

Uses aiosqlite for async operations. Schema versioning enables
future migrations. Serves stale data when the store is empty
(with expiration tracking).
"""

from datetime import datetime, timezone

import aiosqlite

from .models import UnifiedModel

SCHEMA_VERSION = 1

CREATE_SQL = f"""
CREATE TABLE IF NOT EXISTS model_cache (
    model_id    TEXT PRIMARY KEY,
    data        TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);
INSERT OR IGNORE INTO schema_version (version) VALUES ({SCHEMA_VERSION});
"""


class Cache:
    """Async TTL cache backed by SQLite.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.
    ttl_seconds : int
        Default TTL for cached entries (default 3600).
    """

    def __init__(self, db_path: str, ttl_seconds: int = 3600) -> None:
        self._db_path = db_path
        self._ttl = ttl_seconds
        self._conn: aiosqlite.Connection | None = None

    async def _connect(self) -> aiosqlite.Connection:
        if self._conn is None:
            self._conn = await aiosqlite.connect(self._db_path)
            self._conn.row_factory = aiosqlite.Row
            await self._conn.execute("PRAGMA journal_mode=WAL")
            await self._conn.executescript(CREATE_SQL)
            await self._conn.commit()
        return self._conn

    async def get(self, model_id: str) -> UnifiedModel | None:
        """Retrieve a model by ID. Returns ``None`` if missing or expired."""
        conn = await self._connect()
        cursor = await conn.execute(
            "SELECT data FROM model_cache WHERE model_id = ? AND expires_at > ?",
            (model_id, _now_iso()),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return UnifiedModel.model_validate_json(row["data"])

    async def set(self, model: UnifiedModel) -> None:
        """Insert or update a model in the cache."""
        conn = await self._connect()
        now = _now_iso()
        expires = _now_iso(offset=self._ttl)
        await conn.execute(
            "INSERT OR REPLACE INTO model_cache (model_id, data, updated_at, expires_at) "
            "VALUES (?, ?, ?, ?)",
            (model.id, model.model_dump_json(), now, expires),
        )
        await conn.commit()

    async def get_all(self) -> list[UnifiedModel]:
        """Return all non-expired cached models."""
        conn = await self._connect()
        cursor = await conn.execute(
            "SELECT data FROM model_cache WHERE expires_at > ?",
            (_now_iso(),),
        )
        rows = await cursor.fetchall()
        return [UnifiedModel.model_validate_json(row["data"]) for row in rows]

    async def is_stale(self) -> bool:
        """Return ``True`` when there are no valid entries in the cache.

        Effectively: the cache is "stale" if empty or all entries expired.
        """
        conn = await self._connect()
        cursor = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM model_cache WHERE expires_at > ?",
            (_now_iso(),),
        )
        row = await cursor.fetchone()
        return row["cnt"] == 0

    async def clear_expired(self) -> int:
        """Remove all expired entries. Returns the number of rows deleted."""
        conn = await self._connect()
        cursor = await conn.execute(
            "DELETE FROM model_cache WHERE expires_at <= ?",
            (_now_iso(),),
        )
        await conn.commit()
        return cursor.rowcount

    async def close(self) -> None:
        """Close the database connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None


def _now_iso(offset: int | None = None) -> str:
    """Return a naive UTC ISO-8601 timestamp string, optionally offset by *offset* seconds."""
    from datetime import timedelta

    dt = datetime.now(timezone.utc).replace(tzinfo=None)
    if offset is not None:
        dt += timedelta(seconds=offset)
    return dt.isoformat()
