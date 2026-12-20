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
import threading
import time

from config import config
from logger import get_logger

logger = get_logger(__name__)

# None=未初始化；False=上次连接失败哨兵（冷却后再试）；其余=redis 客户端
_client = None
_failed_at = 0.0
# 连接失败后的冷却时间：期间直接降级返回 None，不反复空转；到期后重新尝试连接。
# 之前 False 哨兵是永久的——Redis 恢复后缓存也永远不会再启用，直到重启。
_FAIL_RETRY_INTERVAL = 30.0
# 懒加载/失败重连加锁：并发请求同时进来只建一个连接池，避免重复连接与刷屏警告
_client_lock = threading.Lock()

_DEFAULT_TTL = object()  # 哨兵：区分"未传 ttl → 用默认 TTL"和"显式 ttl=None → 永不过期"


def _mark_failed(client, error: Exception) -> None:
    """命令级失败后进入冷却期：置哨兵，避免后续每个请求都重复等网络超时。

    只重置"当前正在用的这个 client"——避免并发下把别的线程刚重建好的新连接误标失败。
    """
    global _client, _failed_at
    with _client_lock:
        if _client is client:
            _client = False
            _failed_at = time.time()
    logger.warning("Redis 操作失败，冷却期内降级为直接查询：%s", error)


def _get_client():
    """懒加载 redis 客户端（失败后冷却重试，不会永久放弃）。"""
    global _client, _failed_at
    if _client is not None and _client is not False:
        return _client
    if _client is False and time.time() - _failed_at < _FAIL_RETRY_INTERVAL:
        return None
    with _client_lock:
        # 双重检查：等锁期间其他线程可能已经建好连接/标记失败
        if _client is not None and _client is not False:
            return _client
        if _client is False and time.time() - _failed_at < _FAIL_RETRY_INTERVAL:
            return None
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
            _failed_at = time.time()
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
    except Exception as e:
        _mark_failed(client, e)
        return None
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception as e:
        # 缓存值损坏是数据问题，不是 Redis 连接问题——不触发冷却
        logger.warning("Redis 缓存值无法解析：%s", e)
        return None


def set(key: str, value, ttl=_DEFAULT_TTL) -> None:
    """写缓存。ttl 不传用 config.rag_cache_ttl；显式传 None 则永不过期。"""
    if not config.cache_enabled:
        return
    client = _get_client()
    if client is None:
        return
    if ttl is _DEFAULT_TTL:
        ttl = config.rag_cache_ttl
    try:
        payload = json.dumps(value, ensure_ascii=False)
    except Exception as e:
        logger.warning("Redis 缓存值无法序列化：%s", e)
        return
    try:
        client.set(key, payload, ex=ttl)
    except Exception as e:
        _mark_failed(client, e)


def ping() -> bool:
    """健康检查：Redis 可达且 PING 成功返回 True（不可用/未启用返回 False）。"""
    if not config.cache_enabled:
        return False
    client = _get_client()
    if client is None:
        return False
    try:
        return bool(client.ping())
    except Exception as e:
        _mark_failed(client, e)
        return False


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
        _mark_failed(client, e)
