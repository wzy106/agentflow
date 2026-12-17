"""
Day 56：MySQL 对话持久化 —— 让 Agent 记住重启前的对话
========================================================
之前对话记忆只存在内存（server._sessions 字典），服务重启就全丢。
本模块把消息落 MySQL：重启后按 session_id 恢复，对话不丢。

为什么用原生 SQL 而不是 ORM（SQLAlchemy）？
  → 教学/面试价值：能讲清楚建表、连接池、事务这些底层概念，
    符合本项目"从零手写"的定位。ORM 只是帮你拼 SQL，省不了理解。

连接池（_Pool）为什么需要？
  → 每次查询都新开 TCP 连接太贵（握手 + 认证要几十 ms）。
    池子复用已建立的连接，像餐厅留位子——客人走了位子不撤，下一位直接坐。
    这是所有后端面试的高频考点。

用法：
    db.init_db()               # 启动时建表（幂等）
    db.save_message(sid, msg)  # 写一条消息
    db.load_messages(sid)      # 按时间序读出整个会话
"""

import contextlib
import json
import queue
import threading

import pymysql
from pymysql.cursors import DictCursor

from config import config
from logger import get_logger

logger = get_logger(__name__)

# ====================================================================
# 建表 SQL（幂等：CREATE TABLE IF NOT EXISTS）
# ====================================================================
# sessions  : 会话索引（哪个会话存在，最后活跃时间）
# messages  : 消息本体。tool_calls 存 JSON——OpenAI 协议里 assistant 的
#             tool_calls 是嵌套结构，不能塞进普通文本列。
# utf8mb4   : 支持中文 + emoji 的完整 UTF-8（utf8 不够，存不了 4 字节字符）
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id VARCHAR(64) PRIMARY KEY,
    updated_at DATETIME NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS messages (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL,
    role VARCHAR(16) NOT NULL,
    content TEXT,
    tool_call_id VARCHAR(64),
    tool_calls JSON,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    KEY idx_session_created (session_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


class _Pool:
    """手写最小连接池。

    数据结构：一个 queue.Queue 存空闲连接 + 一个 BoundedSemaphore 限制并发借出数。
      - acquire()：先抢一个许可（没有空闲许可就阻塞等待），再从空闲队列取连接；
        队列为空就新建一条。这样并发连接数永远不会超过 max_connections。
      - release()：用完放回队列；放满说明闲得发慌 → 关掉这条（别白占资源），
        最后归还许可。

    之前只有 idle 队列的 maxsize 而没有借用上限——队列空了就无限新建，
    max_connections 形同虚设，高并发下会把 MySQL 的 max_connections 打满。

    并发安全：queue.Queue 自带线程锁，Semaphore 自带计数锁，天然安全。
    """

    def __init__(self, max_connections=5):
        self._max = max_connections
        self._idle = queue.Queue(maxsize=max_connections)
        # 许可数 = 同时在外的连接上限（借出时 acquire，归还时 release）
        self._permits = threading.BoundedSemaphore(max_connections)

    def _new(self) -> object:
        return pymysql.connect(
            host=config.mysql_host,
            port=config.mysql_port,
            user=config.mysql_user,
            password=config.mysql_password,
            database=config.mysql_db,
            charset="utf8mb4",
            autocommit=True,  # 单条写自动提交；多语句事务在 save_message 里显式 BEGIN/COMMIT
            connect_timeout=5,
            cursorclass=DictCursor,
        )

    def acquire(self) -> object:
        self._permits.acquire()
        try:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                conn = self._new()
            # 空闲连接可能已被 MySQL 超时断开——拿回来先 ping 一下，断了就重建连接。
            # 注意：ping() 不带 reconnect 参数（pymysql 1.2+ 已弃用），连接死了会抛异常，
            # 下面的 except 捕获后正好重建，效果一样。
            try:
                conn.ping()
            except Exception:
                with contextlib.suppress(Exception):
                    conn.close()
                conn = self._new()
            return conn
        except BaseException:
            # 建连失败也要归还许可，否则池子会被永久"借空"
            self._permits.release()
            raise

    def release(self, conn) -> None:
        try:
            try:
                self._idle.put_nowait(conn)
            except queue.Full:
                with contextlib.suppress(Exception):
                    conn.close()
        finally:
            self._permits.release()


_pool = _Pool()
_schema_ready = False  # 建表只在首次成功执行一次，避免每个会话都跑一遍 DDL


def init_db() -> None:
    """建表（幂等，启动时调用一次即可）"""
    global _schema_ready
    if _schema_ready:
        return
    conn = _pool.acquire()
    try:
        with conn.cursor() as cur:
            for stmt in _SCHEMA.split(";"):
                if stmt.strip():
                    cur.execute(stmt)
        _schema_ready = True
        logger.info("MySQL 表结构就绪（sessions / messages）")
    finally:
        _pool.release(conn)


def ping() -> bool:
    """健康检查：从连接池借一条连接执行 SELECT 1（失败抛异常，由调用方降级）。"""
    conn = _pool.acquire()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True
    finally:
        _pool.release(conn)


def save_message(session_id: str, msg: dict) -> None:
    """写一条消息（含 assistant 的 tool_calls 结构）。"""

    def _exec(conn) -> None:
        with conn.cursor() as cur:
            # 两条 SQL 要么都成功、要么都不做（显式事务）——
            # 以前 autocommit 下第一条成功第二条失败会留下"有会话无消息"的脏状态
            conn.begin()
            try:
                # upsert 会话最后活跃时间（存在则更新，不存在则插入）
                cur.execute(
                    "INSERT INTO sessions (session_id, updated_at) VALUES (%s, NOW()) "
                    "ON DUPLICATE KEY UPDATE updated_at = NOW()",
                    (session_id,),
                )
                cur.execute(
                    "INSERT INTO messages (session_id, role, content, tool_call_id, tool_calls) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (
                        session_id,
                        msg.get("role", ""),
                        msg.get("content"),
                        msg.get("tool_call_id"),
                        (
                            json.dumps(msg["tool_calls"], ensure_ascii=False)
                            if msg.get("tool_calls")
                            else None
                        ),
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    conn = _pool.acquire()
    try:
        _exec(conn)
    finally:
        _pool.release(conn)


def load_messages(session_id: str, limit: int = 200) -> list[dict]:
    """按时间序读出会话最近 limit 条消息（不含 system——由 ConversationMemory 自己加）。

    会话聊得越久行数越多——不加 LIMIT 全量读回来再被内存滑动窗口裁掉，
    白白拖慢首次加载。这里倒序取最近 limit 条，再翻回时间正序返回。
    """
    conn = _pool.acquire()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content, tool_call_id, tool_calls FROM messages "
                "WHERE session_id = %s AND role <> 'system' "
                "ORDER BY created_at DESC, id DESC LIMIT %s",
                (session_id, limit),
            )
            rows = cur.fetchall()[::-1]
    finally:
        _pool.release(conn)

    msgs = []
    for row in rows:
        msg = {"role": row["role"], "content": row["content"] or ""}
        if row["tool_call_id"]:
            msg["tool_call_id"] = row["tool_call_id"]
        if row["tool_calls"]:
            # MySQL JSON 列在 DictCursor 下可能是 str 或已解析对象，兼容处理
            if isinstance(row["tool_calls"], str):
                msg["tool_calls"] = json.loads(row["tool_calls"])
            else:
                msg["tool_calls"] = row["tool_calls"]
        msgs.append(msg)
    return msgs
