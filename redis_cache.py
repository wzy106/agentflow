"""
Day 56：Redis 缓存封装 —— 热数据加速 + 降级不崩
================================================
用法：缓存层不改变调用方的代码结构——`get` 命中返回数据，未命中返回 None，
调用方再走"真查询"。这套"缓存不命中就回源"的模式（Cache-Aside）是所有
后端面试的标配考点。

设计要点：
  1. Redis 不可用 → 自动降级：get 返回 None、set 静默跳过，业务不受影响。
  2. 连接失败记一次 warning 后置哨兵（False）——不每次都重连空转。
  3. 所有值 JSON 序列化——Redis 只存字符串，结构化数据要打包。

当前接入点：rag.py 的 retrieve() 缓存检索结果（见 rag.py）。
"""

import json

from config import config
from logger import get_logger

logger = get_logger(__name__)

# None=未初始化；False=连接失败哨兵（不再重试）；其余=redis 客户端
_client = None


def _get_client():
    """懒加载 redis 客户端。连接失败一次 → 置 False 哨兵，避免反复空转。"""
    global _client
    if _client is not None:
        return _client if _client else None
    try:
        import redis

        client = redis.Redis.from_url(
            config.redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
            decode_responses=True,
        )
        client.ping()  # 真正建立连接；失败会抛异常
        _client = client
        logger.info("Redis 缓存就绪：%s", config.redis_url)
        return client
    except Exception as e:
        logger.warning("Redis 不可用，缓存降级为直接查询：%s", e)
        _client = False
        return None


def get(key: str):
    """取缓存。未命中 / 缓存未启用 / Redis 不可用 → 返回 None（调用方回源）。"""
    if not config.cache_enabled:
        return None
    client = _get_client()
    if client is None:
        return None
    try:
        raw = client.get(key)
        return json.loads(raw) if raw else None
    except Exception as e:
        logger.warning("Redis get 失败：%s", e)
        return None


def set(key: str, value, ttl: int = None) -> None:
    """写缓存。ttl 默认用 config.rag_cache_ttl；None 则显式不设过期。"""
    if not config.cache_enabled:
        return
    client = _get_client()
    if client is None:
        return
    try:
        client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl or config.rag_cache_ttl)
    except Exception as e:
        logger.warning("Redis set 失败：%s", e)


def delete(key: str) -> None:
    """删除缓存（如 RAG 重新入库后清掉旧结果）。"""
    if not config.cache_enabled:
        return
    client = _get_client()
    if client is None:
        return
    try:
        client.delete(key)
    except Exception as e:
        logger.warning("Redis delete 失败：%s", e)
