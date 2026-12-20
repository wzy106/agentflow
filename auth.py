"""
多用户令牌认证 + 限流工具
============================
从"单一 API Key"升级为"多用户令牌"：
  - config.api_tokens 用 "token:用户名" 列表配置多个用户（如 alice / bob）
  - 兼容旧的 config.api_auth_key（视为用户 admin）
  - 两者都为空 → 不启用认证（本机开发模式，用户记为 anonymous）

限流：SlidingWindowLimiter —— 每个 key（用户，未认证时为客户端 IP）在
60 秒滑动窗口内最多 N 次请求，超限由 server 返回 429 + Retry-After。
滑动窗口相比固定窗口不会在整分钟边界放过双倍突发流量。
"""

import contextvars
import hmac
import ipaddress
import threading
import time
import uuid
from collections import deque

from config import config
from logger import get_logger

logger = get_logger(__name__)

# 当前请求的用户名（由 server 的 auth 中间件 set；下游/日志/会话隔离都读它）
current_user_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_user", default="anonymous"
)


def load_tokens() -> list[tuple[str, str]]:
    """解析并返回 [(token, username), ...]；为空表示未启用认证。"""
    tokens: list[tuple[str, str]] = []
    raw = getattr(config, "api_tokens", "") or ""
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            token, username = item.split(":", 1)
            token, username = token.strip(), username.strip() or "user"
        else:
            token, username = item, "user"
        if token:
            tokens.append((token, username))
    if config.api_auth_key:
        tokens.append((config.api_auth_key, "admin"))
    return tokens


def auth_enabled() -> bool:
    """是否启用了认证（配置了任意令牌 / API_AUTH_KEY）。"""
    return bool(load_tokens())


def is_admin(user: str | None = None) -> bool:
    """当前用户是否管理员：未启用认证（本机单用户）默认放行；admin 或 ADMIN_USERS 名单。

    用途：/rag/upload 这类会影响全局知识库的操作只允许管理员。
    """
    if not auth_enabled():
        return True
    if user is None:
        user = current_user_var.get()
    if user == "admin":  # API_AUTH_KEY 映射的用户名
        return True
    admins = {
        name.strip() for name in (getattr(config, "admin_users", "") or "").split(",") if name
    }
    return user in admins


def authenticate(authorization: str) -> str | None:
    """校验 Authorization: Bearer <token>，成功返回用户名，失败返回 None。

    遍历所有令牌做恒定时间比较（不提前 break）——避免时序侧信道
    依赖"第几个令牌匹配"推测令牌顺序/数量。
    """
    if not authorization or not authorization.startswith("Bearer "):
        return None
    provided = authorization[len("Bearer ") :]
    matched_user = None
    for token, username in load_tokens():
        if hmac.compare_digest(provided, token):
            matched_user = username
    return matched_user


class SlidingWindowLimiter:
    """按 key 的滑动窗口限流器：window 秒内最多 limit 次。

    数据结构：{key: deque[请求时间戳]}。allow(key) 先剔除窗口外的旧时间戳，
    数量未达上限就记录本次时间并放行，否则拒绝。

    内存上限：匿名限流的 key 可能来自大量不同 IP。key 数量超过 max_keys 时
    先清掉窗口外的过期 key，仍超限则按最后活跃时间淘汰最旧的——
    防止限流器字典无限膨胀（Redis 长时间不可用时的降级路径尤其需要）。
    """

    def __init__(self, limit: int = 120, window: float = 60.0, max_keys: int = 10000):
        self.limit = limit
        self.window = window
        self.max_keys = max_keys
        self._events: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            bucket = self._events.get(key)
            if bucket is None:
                if len(self._events) >= self.max_keys:
                    self._evict(now, protect=key)
                bucket = deque()
                self._events[key] = bucket
            cutoff = now - self.window
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False
            bucket.append(now)
            return True

    def _evict(self, now: float, protect: str) -> None:
        """清过期 key；仍超上限按最后活跃时间淘汰最旧（不淘汰当前 key）。"""
        cutoff = now - self.window
        for k in [
            k for k, dq in self._events.items() if k != protect and (not dq or dq[-1] <= cutoff)
        ]:
            del self._events[k]
        overflow = len(self._events) - self.max_keys + 1  # +1 = 即将插入的新 key
        if overflow > 0:
            oldest = sorted(
                (dq[-1] if dq else float("-inf"), k)
                for k, dq in self._events.items()
                if k != protect
            )
            for _, k in oldest[:overflow]:
                del self._events[k]

    def reset(self) -> None:
        """清空所有计数（测试 / 热更新配置时用）。"""
        with self._lock:
            self._events.clear()


# Redis 滑动窗口的原子实现：清理过期成员 → 计数 → 未满则写入 → 续期。
# Lua 脚本在 Redis 单线程里原子执行，多 worker 并发下不会出现"都读到不满、都放行"的竞态。
_REDIS_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
    return 0
end
redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, math.floor(window * 1000) + 1000)
return 1
"""


def _redis_client():
    """获取 Redis 客户端（不可用返回 None）——独立函数方便测试 mock 注入。"""
    from redis_cache import _get_client

    return _get_client()


class RedisRateLimiter:
    """滑动窗口限流：优先 Redis（多 worker 共享配额），失败自动降级进程内内存。

    Redis 侧用 ZSET 存窗口内请求时间戳（score=毫秒级时间），Lua 原子完成
    "清理过期 → 计数 → 写入"；Redis 不可用 / 调用异常时退回 SlidingWindowLimiter，
    限流依然生效，只是配额不跨进程共享。
    """

    _KEY_PREFIX = "ratelimit:"

    def __init__(self, limit: int = 120, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._memory = SlidingWindowLimiter(limit, window)

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        client = _redis_client()
        if client is not None:
            try:
                ts = time.time() if now is None else now
                allowed = client.eval(
                    _REDIS_WINDOW_LUA,
                    1,
                    self._KEY_PREFIX + key,
                    ts,
                    self.window,
                    self.limit,
                    f"{ts}:{uuid.uuid4().hex}",
                )
                return bool(int(allowed))
            except Exception as e:
                logger.warning("Redis 限流失败，降级为内存限流：%s", e)
        self._memory.limit = self.limit
        self._memory.window = self.window
        return self._memory.allow(key, now=now)

    def reset(self) -> None:
        """清空计数：本地内存 + Redis 中本限流器的 key（测试 / 热更新配置时用）。

        只清内存不够——Redis 可用时配额计数在共享存储里，残留计数会让
        reset 之后的下一次请求继续被 429 拦截（测试之间也会互相污染）。
        """
        self._memory.reset()
        client = _redis_client()
        if client is None:
            return
        try:
            keys = list(client.scan_iter(match=self._KEY_PREFIX + "*", count=200))
            if keys:
                client.delete(*keys)
        except Exception as e:
            logger.warning("Redis 限流计数重置失败（仅清空本地内存）：%s", e)


def resolve_client_ip(x_forwarded_for: str | None, peer_host: str, trust_proxy: bool) -> str:
    """解析客户端真实 IP（用于限流 key 与认证失败日志）。

    安全要点：
      - 仅当显式配置 TRUST_PROXY_HEADERS=true 才采信 X-Forwarded-For；
        否则直连客户端可以随手伪造该头，每个假 IP 拿一份新限流配额。
      - 取**最右**一段：可信反代追加时把"它看到的客户端地址"放在末尾，
        最左段可能是客户端自己塞进去的伪造值。
      - ipaddress 校验格式，非法值（如 "abc" / 超长串）回退到直连 peer 地址，
        防止脏头撑大限流器 key 空间。
    """
    if trust_proxy and x_forwarded_for:
        parts = [p.strip() for p in x_forwarded_for.split(",") if p.strip()]
        if parts:
            try:
                return str(ipaddress.ip_address(parts[-1]))
            except ValueError:
                pass
    return peer_host
