"""
真实 Redis 集成测试（@slow）—— 验证 Lua 限流 / 分布式锁 / 会话快照在真 Redis 上的行为

需要本机 Redis 在 127.0.0.1:6379（docker compose up -d redis）。
默认 `-m "not slow"` 会跳过；本地手动 `pytest -m slow tests/test_redis_integration.py`。
"""

import socket
import time
import uuid

import pytest


def _redis_up() -> bool:
    s = socket.socket()
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", 6379))
        return True
    except OSError:
        return False
    finally:
        s.close()


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _redis_up(), reason="Redis 未运行（docker compose up -d redis）"),
]


def _client():
    from redis_cache import _get_client

    c = _get_client()
    if c is None:
        pytest.skip("Redis 客户端不可用")
    return c


class TestRedisRateLimiterIntegration:
    def test_lua_sliding_window_limits(self):
        from auth import RedisRateLimiter

        client = _client()
        key = f"ratelimit:test-{uuid.uuid4().hex}"
        try:
            limiter = RedisRateLimiter(limit=2, window=60)
            assert limiter.allow(key) is True
            assert limiter.allow(key) is True
            assert limiter.allow(key) is False  # 第 3 次超限
        finally:
            client.delete(key)

    def test_lua_window_slides_after_expiry(self):
        from auth import RedisRateLimiter

        client = _client()
        key = f"ratelimit:test-{uuid.uuid4().hex}"
        try:
            limiter = RedisRateLimiter(limit=1, window=1)
            assert limiter.allow(key) is True
            assert limiter.allow(key) is False
            time.sleep(1.1)
            assert limiter.allow(key) is True  # 旧时间戳滑出窗口
        finally:
            client.delete(key)


class TestRedisLockIntegration:
    @pytest.mark.asyncio
    async def test_mutual_exclusion_and_release(self):
        from distributed_lock import _RELEASE_LUA, RedisLock  # noqa: F401

        client = _client()
        key = f"sessionlock:test-{uuid.uuid4().hex}"
        lock1 = RedisLock(key, ttl_ms=5000, wait_timeout=0.2)
        lock2 = RedisLock(key, ttl_ms=5000, wait_timeout=0.2)
        try:
            assert await lock1.acquire() is True
            assert await lock2.acquire() is False  # 锁被持有，等待超时
            await lock1.release()
            assert await lock2.acquire() is True
            await lock2.release()
            assert client.get(key) is None
        finally:
            client.delete(key)

    @pytest.mark.asyncio
    async def test_renew_extends_ttl_and_token_checked_release(self):
        from distributed_lock import RedisLock

        client = _client()
        key = f"sessionlock:test-{uuid.uuid4().hex}"
        lock = RedisLock(key, ttl_ms=5000, wait_timeout=0.2)
        try:
            assert await lock.acquire() is True
            await lock._renew_once()
            assert client.pttl(key) > 0
            # 模拟锁已被换主：token 不一致时 release 不能删掉别人的锁
            client.set(key, "someone-else")
            await lock.release()
            # _get_client() 配置了 decode_responses=True，读回的是 str 而不是 bytes
            assert client.get(key) == "someone-else"
        finally:
            client.delete(key)


class TestSessionStoreIntegration:
    def test_snapshot_roundtrip_with_ttl(self):
        import session_store

        client = _client()
        scoped = f"test-{uuid.uuid4().hex}:sid"
        key = f"session:{scoped}"
        try:
            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
            ]
            session_store.save_session(scoped, msgs)
            loaded = session_store.load_session(scoped)
            assert loaded == [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
            ]
            assert client.ttl(key) > 0
        finally:
            client.delete(key)
