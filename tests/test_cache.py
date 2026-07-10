"""Tests for the async SQLite TTL cache — set/get, TTL expiry, flush, persistence."""

import pytest

from model_router.collector.cache import Cache
from model_router.collector.models import UnifiedModel


@pytest.fixture
async def cache(tmp_path) -> Cache:
    """Return a Cache backed by a temporary database with a short TTL."""
    db = str(tmp_path / "test_cache.db")
    c = Cache(db, ttl_seconds=60)
    yield c
    await c.close()


@pytest.mark.asyncio
async def test_set_and_get(cache: Cache) -> None:
    model = UnifiedModel(id="openai/gpt-4", provider="OpenAI")
    await cache.set(model)

    retrieved = await cache.get("openai/gpt-4")
    assert retrieved is not None
    assert retrieved.id == "openai/gpt-4"
    assert retrieved.provider == "OpenAI"


@pytest.mark.asyncio
async def test_get_missing_returns_none(cache: Cache) -> None:
    result = await cache.get("nonexistent")
    assert result is None


@pytest.mark.asyncio
async def test_get_all_empty(cache: Cache) -> None:
    all_models = await cache.get_all()
    assert all_models == []


@pytest.mark.asyncio
async def test_get_all_returns_all_non_expired(cache: Cache) -> None:
    m1 = UnifiedModel(id="model-a", provider="P1")
    m2 = UnifiedModel(id="model-b", provider="P2")
    await cache.set(m1)
    await cache.set(m2)

    all_models = await cache.get_all()
    assert len(all_models) == 2
    ids = {m.id for m in all_models}
    assert ids == {"model-a", "model-b"}


@pytest.mark.asyncio
async def test_set_overwrites_existing(cache: Cache) -> None:
    model = UnifiedModel(id="openai/gpt-4", provider="OpenAI", context_length=4096)
    await cache.set(model)

    model.context_length = 8192
    await cache.set(model)

    retrieved = await cache.get("openai/gpt-4")
    assert retrieved is not None
    assert retrieved.context_length == 8192


@pytest.mark.asyncio
async def test_is_stale_true_when_empty(cache: Cache) -> None:
    assert await cache.is_stale() is True


@pytest.mark.asyncio
async def test_is_stale_false_when_data(cache: Cache) -> None:
    model = UnifiedModel(id="m", provider="P")
    await cache.set(model)
    assert await cache.is_stale() is False


@pytest.mark.asyncio
async def test_clear_expired_removes_expired_entries(cache: Cache) -> None:
    # Use a separate cache with a zero TTL
    db_path = cache._db_path
    expired_cache = Cache(db_path, ttl_seconds=0)
    model = UnifiedModel(id="expired-model", provider="P")
    await expired_cache.set(model)
    await expired_cache.close()

    # Re-open with the original cache instance
    count = await cache.clear_expired()
    assert count >= 1

    retrieved = await cache.get("expired-model")
    assert retrieved is None


@pytest.mark.asyncio
async def test_close_reconnect(cache: Cache) -> None:
    await cache.set(UnifiedModel(id="m", provider="P"))
    await cache.close()

    # Re-opening the same path — cache should still have the data
    await cache._connect()  # force re-connect
    retrieved = await cache.get("m")
    assert retrieved is not None
    assert retrieved.id == "m"


@pytest.mark.asyncio
async def test_persistence_across_instances(tmp_path) -> None:
    """Data written by one Cache instance can be read by another (same db path)."""
    db = str(tmp_path / "persist_test.db")

    c1 = Cache(db)
    await c1.set(UnifiedModel(id="persist-me", provider="P"))
    await c1.close()

    c2 = Cache(db)
    retrieved = await c2.get("persist-me")
    await c2.close()

    assert retrieved is not None
    assert retrieved.id == "persist-me"
