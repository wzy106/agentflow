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
import time
from collections import deque

from config import config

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
    """

    def __init__(self, limit: int = 120, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._events: dict[str, deque] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        bucket = self._events.get(key)
        if bucket is None:
            bucket = deque()
            self._events[key] = bucket
        cutoff = now - self.window
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.limit:
            return False
        bucket.append(now)
        return True

    def reset(self) -> None:
        """清空所有计数（测试 / 热更新配置时用）。"""
        self._events.clear()
