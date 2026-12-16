"""
Redis 会话缓存 —— 多 worker 共享对话消息快照
==============================================
为什么需要？
  之前会话记忆 `_sessions` 只存在当前进程内存：开 2 个 uvicorn worker 后，
  同一 session 的请求落到不同 worker 会各自从 MySQL 恢复旧快照（还有异步落库延迟），
  用户会感觉"聊一句忘一句"。

做法：
  - key：`session:{用户}:{session_id}`（复用 _scoped_sid，天然隔离用户）
  - value：最近 60 条消息的 JSON 列表（不含 system——system prompt 由记忆类自己加）
  - TTL：24h；写入方=持有分布式会话锁的那个 worker（/chat 结束时整份快照回写）
  - Redis 不可用：load 返回 None（走本地记忆 / MySQL 兜底），save 静默 no-op

一致性说明：快照是"整份覆盖"而不是逐条 append —— 配合分布式锁串行写入，
不会出现两个 worker 交错追加导致顺序错乱。
"""

from logger import get_logger
from redis_cache import get as cache_get
from redis_cache import set as cache_set

logger = get_logger(__name__)

SESSION_CACHE_TTL = 86400  # 24h
_MAX_SNAPSHOT_MESSAGES = 60  # 比 memory.max_messages(20) 大，留出缓冲与 tool 配对完整性
_KEY_PREFIX = "session:"


def _key(scoped_sid: str) -> str:
    return f"{_KEY_PREFIX}{scoped_sid}"


def load_session(scoped_sid: str) -> list[dict] | None:
    """读取会话快照。无缓存 / Redis 不可用返回 None（调用方走本地兜底）。"""
    data = cache_get(_key(scoped_sid))
    if not isinstance(data, list):
        return None
    return [m for m in data if isinstance(m, dict)]


def save_session(scoped_sid: str, messages: list[dict]) -> None:
    """整份覆盖写入会话快照（去掉 system、限制长度）。Redis 不可用时静默跳过。"""
    snapshot = [m for m in messages if m.get("role") != "system"][-_MAX_SNAPSHOT_MESSAGES:]
    if not snapshot:
        return
    cache_set(_key(scoped_sid), snapshot, ttl=SESSION_CACHE_TTL)
