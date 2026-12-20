"""
redis_cache.py 单元测试 —— 缓存降级 + Redis 集成（Day 56）

Redis 集成测试标 @slow：需要本地 Redis（docker compose up -d redis）。
Redis 没起来时缓存自动降级——get 返回 None，调用方回源，功能不受影响。
"""

import socket

import pytest

from config import config


def socket_available(port: int) -> bool:
    """探测本机端口是否可达（只读检查）"""
    s = socket.socket()
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


needs_redis = pytest.mark.skipif(
    not socket_available(6379), reason="Redis 未运行（docker compose up -d redis）"
)


class TestRedisCacheDegrade:
    """降级路径（不需要 Redis）"""

    def test_cache_disabled_returns_none(self, monkeypatch):
        """缓存关闭时 get 返回 None（调用方直接回源）"""
        from redis_cache import get

        monkeypatch.setattr(config, "cache_enabled", False)
        assert get("some-key") is None

    def test_cache_enabled_but_redis_down_returns_none(self, monkeypatch):
        """缓存开启但 Redis 不可用 → 降级返回 None（不抛异常）"""
        from redis_cache import get

        monkeypatch.setattr(config, "cache_enabled", True)
        if socket_available(6379):
            pytest.skip("Redis 正在运行，跳过降级路径测试")
        assert get("some-key") is None

    def test_command_failure_enters_cooldown(self, monkeypatch):
        """连接突然断开：一次失败后进入冷却，后续请求不再反复等超时"""
        import redis_cache

        class FlakyRedis:
            def __init__(self):
                self.calls = 0

            def get(self, key):
                self.calls += 1
                raise ConnectionError("redis down")

        fake = FlakyRedis()
        monkeypatch.setattr(config, "cache_enabled", True)
        monkeypatch.setattr(redis_cache, "_client", fake)
        monkeypatch.setattr(redis_cache, "_failed_at", 0.0)

        assert redis_cache.get("k") is None
        assert redis_cache._client is False
        assert redis_cache.get("k") is None
        assert fake.calls == 1  # 冷却期内直接降级，不再打到故障连接


class TestRedisCacheIntegration:
    """Redis 真连接（标 @slow）"""

    @needs_redis
    def test_set_get_roundtrip(self):
        from redis_cache import delete, get, set

        key = "test-cache-key"
        delete(key)
        assert get(key) is None
        set(key, ["结果1", "结果2"], ttl=60)
        assert get(key) == ["结果1", "结果2"]
        delete(key)

    @needs_redis
    def test_ttl_expiry(self):
        import time

        from redis_cache import delete, get, set

        key = "test-ttl-key"
        delete(key)
        set(key, "x", ttl=1)
        assert get(key) == "x"
        time.sleep(1.2)
        assert get(key) is None
