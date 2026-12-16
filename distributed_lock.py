"""
Redis 分布式锁 —— 同一会话跨 worker 串行执行
================================================
问题：`server._get_session_lock` 是进程内的 `asyncio.Lock`——多 worker 时
两个 worker 各有一把锁，同一 session 的并发请求互不感知，仍会改写对方记忆。

实现：SET key token NX PX ttl 争锁（经典 Redis 分布式锁）
  - 获取：`SET sessionlock:{user}:{sid} <随机token> NX PX 60000`
    NX 保证只有一个人成功；PX 给锁过期时间，持有者崩溃后自动释放。
  - 续期：长 LLM 流式回答可能超过 TTL，后台任务每 ttl/3 用 Lua 校验 token 后 PEXPIRE 续命。
  - 释放：用 Lua "GET 比对 token 相同才 DEL"——防止锁过期后误删别人拿到的锁。
  - 降级：Redis 不可用/调用异常 → 视为已获取（只靠进程内 asyncio.Lock 兜底）。

等待策略：拿不到锁时每隔 poll_interval 重试，直到 wait_timeout 超时返回 False
（由调用方返回"会话正忙"）；不无限阻塞。
"""

import asyncio
import contextlib
import uuid

from logger import get_logger

logger = get_logger(__name__)

# 释放：只有 token 跟自己的一致才删（防误删别人的锁）
_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

# 续期：token 一致才续 PEXPIRE
_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""


def _redis_client():
    """获取 Redis 客户端（不可用返回 None）——独立函数方便测试 monkeypatch。"""
    from redis_cache import _get_client

    return _get_client()


class RedisLock:
    """异步上下文管理器：Redis 分布式锁（失败自动降级为"无跨进程互斥"）。"""

    def __init__(
        self,
        key: str,
        ttl_ms: int = 60000,
        wait_timeout: float = 30.0,
        poll_interval: float = 0.05,
    ):
        self.key = key
        self.ttl_ms = ttl_ms
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self.token = uuid.uuid4().hex  # 锁持有者身份；释放/续期都要校验
        self._client = None
        self._acquired = False
        self._degraded = False
        self._renew_task: asyncio.Task | None = None

    async def acquire(self) -> bool:
        """获取锁。成功（或 Redis 不可用降级）返回 True；等待超时返回 False。"""
        if self._acquired:
            return True
        client = _redis_client()
        if client is None:
            self._degraded = True
            self._acquired = True
            return True

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.wait_timeout
        while True:
            try:
                ok = await asyncio.to_thread(
                    client.set, self.key, self.token, nx=True, px=self.ttl_ms
                )
            except Exception as e:
                logger.warning("Redis 分布式锁异常，降级为进程内锁：%s", e)
                self._degraded = True
                self._acquired = True
                return True
            if ok:
                self._client = client
                self._acquired = True
                self._start_renew()
                return True
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(self.poll_interval)

    def _start_renew(self) -> None:
        """后台每 ttl/3 续期一次；持有者还活着锁就不会过期。"""
        if self._degraded:
            return
        interval = max(self.ttl_ms / 3000.0, 0.01)

        async def _loop():
            while True:
                await asyncio.sleep(interval)
                await self._renew_once()

        self._renew_task = asyncio.create_task(_loop())

    async def _renew_once(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            await asyncio.to_thread(client.eval, _RENEW_LUA, 1, self.key, self.token, self.ttl_ms)
        except Exception as e:
            logger.warning("Redis 锁续期失败：%s", e)

    async def release(self) -> None:
        """停止续期 + 用 Lua 校验 token 后删除锁（幂等）。"""
        task, self._renew_task = self._renew_task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if not self._acquired:
            return
        self._acquired = False
        client, self._client = self._client, None
        if self._degraded or client is None:
            return
        try:
            await asyncio.to_thread(client.eval, _RELEASE_LUA, 1, self.key, self.token)
        except Exception as e:
            logger.warning("Redis 锁释放失败（将由 TTL 自动过期）：%s", e)

    async def __aenter__(self):
        if not await self.acquire():
            raise TimeoutError(f"获取分布式锁超时：{self.key}")
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.release()
