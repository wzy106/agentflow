"""
Day 6：Web 服务 —— 把 Agent 变成网页（已更新 Q&A 21 条）
=========================================================
用 FastAPI 把之前命令行里的 Agent 变成浏览器可访问的网页服务。
前端（HTML）是装修，后端（/chat 接口 + SSE）是你的专业范围。
"""

import asyncio
import atexit
import contextlib
import json
import queue
import threading
import time
import uuid
from pathlib import Path

# time.perf_counter() → 高精度计时，log_middleware 里算每个请求的耗时
from fastapi import FastAPI, Request

# FastAPI              → Python 的 Web 框架，创建网页服务
# Request              → 请求对象，前端发来的所有数据
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

# HTMLResponse          → 返回网页
# StreamingResponse      → 返回持续推送的数据流（SSE）
# JSONResponse           → 返回 JSON 格式响应（如 401 认证失败）
import metrics
from agent import react_stream, shared_client
from auth import (
    RedisRateLimiter,
    auth_enabled,
    authenticate,
    current_user_var,
    is_admin,
    load_tokens,
    resolve_client_ip,
)
from config import config
from distributed_lock import RedisLock
from feedback import ALLOWED_FEEDBACK, save_feedback
from fraud_pipeline import assess_listing_stream
from guard import InputGuard, SessionGuard
from logger import get_logger, request_id_var
from memory import ConversationMemory
from orchestrator import Orchestrator
from rag import rag
from redis_cache import get as cache_get
from redis_cache import set as cache_set
from session_store import load_session, save_session

logger = get_logger(__name__)
# __name__ = "server"（或 "__main__"，直接运行时）→ 挂在 agent 树下

# 全进程共享同一个 LLM client（与 Agent / Orchestrator 同一个连接池）；
# 保留模块名 client 以兼容测试里的 monkeypatch（test_server 替换 server.client）
client = shared_client


# ====== 会话记忆（按 session_id 隔离） ======
# 之前是单个全局 memory——所有用户的聊天都写进同一本日记，
# 用户 A 的上下文会串到用户 B，多个并发 SSE 还会同时写坏同一个列表。
# 改成"会话 → 独立记忆"的字典，并带 LRU 淘汰防止无限膨胀。
_sessions = {}  # session_id -> (ConversationMemory, last_active_ts)
_session_guards = {}  # session_id -> SessionGuard（会话级安全追踪，Web 入口同样生效）
_sessions_lock = threading.Lock()  # 记忆可能在 to_thread 里构建——字典操作加锁
_MAX_SESSIONS = 100
MAX_MESSAGE_CHARS = 8000  # 单条消息长度上限（防止超长输入撑爆 prompt / 内存）
# 会话键（含用户前缀，如 "anonymous:xxx"）总长度上限——与 MySQL session_id VARCHAR(64) 对齐
MAX_SESSION_ID_CHARS = 64
# 同一会话串行执行：两个 /chat 并发打同一个 session_id 会把同一份记忆写乱
_session_locks: dict = {}
# 请求级限流器：优先 Redis（多 worker 共享配额），Redis 不可用自动降级进程内内存
_rate_limiter = RedisRateLimiter(limit=config.rate_limit_per_minute)
# 免认证/限流的路径：首页、API 文档、健康检查
_AUTH_WHITELIST = ("/", "/docs", "/openapi.json", "/health", "/health/ready")
# 护栏状态外置到 Redis（多 worker 共享会话锁定/可疑计数）；TTL 24h
_GUARD_STATE_TTL = 86400
# 分布式会话锁：TTL 60s（后台每 1/3 TTL 自动续期）；等锁上限 30s
SESSION_LOCK_TTL_MS = 60000
SESSION_LOCK_WAIT_SECONDS = 30.0


def _scoped_sid(session_id: str = "") -> str:
    """会话键带用户维度——不同用户即便填同一个 session_id 也互相隔离、互不可见"""
    return f"{current_user_var.get()}:{session_id or 'default'}"


# /metrics 的 path 标签只允许有限取值（固定路由），防止陌生人请求随机 URL
# 制造无限多 label 组合（时间序列基数爆炸 → 内存越吃越多）
_METRIC_PATH_FALLBACKS = frozenset(
    {
        "/",
        "/docs",
        "/openapi.json",
        "/health",
        "/health/ready",
        "/chat",
        "/chat/history",
        "/orchestrate",
        "/fraud/check",
        "/fraud/feedback",
        "/rag/upload",
        "/rag/search",
        "/me",
        "/metrics",
    }
)


def _metric_path(request: Request) -> str:
    """指标用的 path 标签：优先路由模板（如 /items/{id}），否则白名单匹配，都不中归并为 <unmatched>。"""
    route = request.scope.get("route")
    if route is not None:
        return getattr(route, "path", "<unmatched>")
    raw = request.url.path
    return raw if raw in _METRIC_PATH_FALLBACKS else "<unmatched>"


def _client_ip(request: Request) -> str:
    """客户端 IP：仅在显式 TRUST_PROXY_HEADERS=true 时才采信 X-Forwarded-For。"""
    peer = request.client.host if request.client else "unknown"
    return resolve_client_ip(
        request.headers.get("x-forwarded-for"), peer, config.trust_proxy_headers
    )


def _web_allowed_tools() -> list[str] | None:
    """Web /chat 的默认工具白名单（WEB_ALLOWED_TOOLS，留空 = 全部工具）。"""
    raw = (config.web_allowed_tools or "").strip()
    if not raw:
        return None
    return [tool.strip() for tool in raw.split(",") if tool.strip()]


def _get_session_lock(sid: str) -> asyncio.Lock:
    """按会话取一把 asyncio.Lock（绑定当前事件循环——测试里多个 loop 复用也安全）"""
    loop = asyncio.get_running_loop()
    key = _scoped_sid(sid)
    entry = _session_locks.get(key)
    if entry is None or entry[0] is not loop:
        entry = (loop, asyncio.Lock())
        _session_locks[key] = entry
    return entry[1]


def get_session_guard(session_id: str = "") -> SessionGuard:
    """按会话返回独立的 SessionGuard——连续可疑输入锁定会话，Web 入口同样生效。"""
    sid = _scoped_sid(session_id)
    with _sessions_lock:
        guard = _session_guards.get(sid)
        if guard is None:
            guard = SessionGuard()
            _session_guards[sid] = guard
        return guard


def _check_input_guard(user_input: str, session_id: str) -> str | None:
    """输入护栏 + 会话锁定；Redis 可用时把护栏状态读写到共享存储（多 worker 共享锁定）。

    流程：读 Redis 状态 → 覆盖本地 guard → 扫描/计数 → 写回 Redis。
    Redis 不可用时 redis_cache 自动返回 None / 静默跳过，仍走本进程内状态。
    """
    guard = get_session_guard(session_id)
    state_key = f"guard:{_scoped_sid(session_id)}"
    state = cache_get(state_key)
    if isinstance(state, dict):
        guard.load_state(state)
    blocked_msg = InputGuard.check_with_session(user_input, guard)
    cache_set(state_key, guard.export_state(), ttl=_GUARD_STATE_TTL)
    return blocked_msg


def _snapshot_messages(mem: ConversationMemory) -> list[dict]:
    """会话快照内容：去掉 system 消息（快照只存对话本体，system 由记忆类自己锚定）"""
    return [m for m in mem.get_messages() if m.get("role") != "system"]


def _refresh_memory_from_cache(mem: ConversationMemory, session_id: str) -> bool:
    """多 worker 共享：从 Redis 读取该会话最新快照覆盖本地记忆（无快照则保持原样）。"""
    cached = load_session(_scoped_sid(session_id))
    if cached:
        mem.replace_messages(cached)
        return True
    return False


def _persist_snapshot(mem: ConversationMemory, session_id: str) -> None:
    """把本轮结束后的最新记忆快照写回 Redis（其他 worker / 历史恢复共享）。"""
    save_session(_scoped_sid(session_id), _snapshot_messages(mem))


# ====== 异步落库：消息先入队，后台单线程顺序写 MySQL ======
# 之前 persist 回调直接在事件循环线程里同步跑 pymysql INSERT，
# 每轮工具调用 3-4 次同步写库会卡住所有并发 SSE 连接。
_persist_queue: queue.Queue = queue.Queue()
_persist_worker_lock = threading.Lock()
_persist_worker_started = False


def _persist_loop() -> None:
    from db import save_message

    while True:
        sid, msg = _persist_queue.get()
        try:
            save_message(sid, msg)
        except Exception as e:
            logger.warning("消息落库失败（session=%s）：%s", sid, e)
        finally:
            _persist_queue.task_done()


def flush_persist_queue(timeout: float = 5.0, q: queue.Queue | None = None) -> bool:
    """优雅关停：等待后台落库线程把已入队的消息全部写完（最多等 timeout 秒）。

    返回 True=队列已清空；False=超时仍有未完成项。
    进程退出时 atexit 自动调用，避免 daemon 线程被直接掐断丢最后几条消息。
    """
    target = q if q is not None else _persist_queue
    done = threading.Event()

    def _wait():
        target.join()
        done.set()

    threading.Thread(target=_wait, daemon=True, name="persist-flush").start()
    return done.wait(timeout)


atexit.register(lambda: flush_persist_queue(5.0))


def _enqueue_persist(sid: str, msg: dict) -> None:
    """非阻塞持久化回调——入队即返回，由后台线程按顺序写库。"""
    global _persist_worker_started
    with _persist_worker_lock:
        if not _persist_worker_started:
            threading.Thread(target=_persist_loop, daemon=True, name="agentflow-persist").start()
            _persist_worker_started = True
    _persist_queue.put((sid, msg))


def _build_memory(sid: str) -> ConversationMemory:
    """构造会话记忆。

    memory 模式：直接新建空记忆（纯内存，重启丢失）。
    mysql 模式（Day 56）：从库恢复历史消息 + 挂持久化回调（新消息异步入队落库）。
    库里恢复失败时降级为内存记忆，不拖垮对话。
    """
    if config.memory_storage == "mysql":
        try:
            from db import init_db, load_messages

            init_db()
            mem = ConversationMemory(
                system_prompt=config.system_prompt,
                persist=_enqueue_persist,
                session_id=sid,
            )
            for msg in load_messages(sid):
                mem.messages.append(msg)
            return mem
        except Exception as e:
            logger.warning("MySQL 加载会话 %s 失败，降级为内存记忆：%s", sid, e)
    return ConversationMemory(system_prompt=config.system_prompt)


def get_session_memory(session_id: str = "") -> ConversationMemory:
    """按会话返回独立的对话记忆——不同用户/会话互不串号。"""
    sid = _scoped_sid(session_id)
    with _sessions_lock:
        entry = _sessions.get(sid)
        if entry is None:
            if len(_sessions) >= _MAX_SESSIONS:
                # 淘汰最久未访问的会话（记忆、护栏、锁一起清）
                oldest = min(_sessions, key=lambda k: _sessions[k][1])
                del _sessions[oldest]
                _session_guards.pop(oldest, None)
                _session_locks.pop(oldest, None)
            _sessions[sid] = (_build_memory(sid), time.time())
            return _sessions[sid][0]
        _sessions[sid] = (entry[0], time.time())  # 刷新最近活跃时间
        return entry[0]


_STREAM_END = object()


async def _stream_llm(messages, tools=None):
    """流式调用 LLM，产出两类事件：

    - ("delta", 文本增量)：边生成边推给前端，实现打字机效果
    - ("final", 完整消息 dict)：流结束后返回 {"content": str, "tool_calls": [...] or None}

    主模型在尚未产出任何文本前失败时，自动降级到备用模型；
    流中途失败无法降级（前端已看到部分内容），直接 yield ("error", 信息)。

    并发要点：OpenAI SDK 是同步客户端，`create()` 与 `next(stream)` 都会阻塞
    网络读——直接在事件循环里迭代会把整个进程卡在等 chunk 上（其他 SSE、心跳
    全停）。这里统一丢进 `asyncio.to_thread`，每片之间让出事件循环。
    """
    models = [config.primary_model]
    if config.backup_model and config.backup_model != config.primary_model:
        models.append(config.backup_model)
    for model_name in models:
        emitted = False
        started = time.perf_counter()
        stream_obj = None
        try:
            stream_obj = await asyncio.to_thread(
                client.chat.completions.create,
                model=model_name,
                messages=messages,
                tools=tools,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                stream=True,
                timeout=config.llm_timeout,  # 模型卡死时不再永久挂起
            )
            content_parts = []
            tool_calls = []
            iterator = iter(stream_obj)
            try:
                while True:
                    chunk = await asyncio.to_thread(next, iterator, _STREAM_END)
                    if chunk is _STREAM_END:
                        break
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    # 文本增量 → 实时推给前端
                    if delta and delta.content:
                        content_parts.append(delta.content)
                        emitted = True
                        yield ("delta", delta.content)
                    # tool_calls 是分片累积的：每个 index 一个，name/arguments 逐片拼接
                    if delta and delta.tool_calls:
                        for tc in delta.tool_calls:
                            if tc.index is None:
                                continue
                            while len(tool_calls) <= tc.index:
                                tool_calls.append(
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    }
                                )
                            slot = tool_calls[tc.index]
                            if tc.id:
                                slot["id"] = tc.id
                            if tc.function:
                                if tc.function.name:
                                    slot["function"]["name"] += tc.function.name
                                if tc.function.arguments:
                                    slot["function"]["arguments"] += tc.function.arguments
            finally:
                close = getattr(stream_obj, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
            yield ("final", {"content": "".join(content_parts), "tool_calls": tool_calls or None})
            elapsed = time.perf_counter() - started
            metrics.inc("agentflow_llm_requests_total", {"model": model_name, "outcome": "success"})
            metrics.observe(
                "agentflow_llm_request_duration_seconds", elapsed, {"model": model_name}
            )
            return
        except Exception as e:
            elapsed = time.perf_counter() - started
            metrics.inc("agentflow_llm_requests_total", {"model": model_name, "outcome": "failure"})
            metrics.observe(
                "agentflow_llm_request_duration_seconds", elapsed, {"model": model_name}
            )
            if emitted:
                # 已经给前端推过内容，无法回退重来
                logger.error("模型 %s 流式中途失败：%s", model_name, e)
                yield ("error", f"模型响应中断：{e}")
                return
            logger.warning("模型 %s 流式调用失败：%s，尝试降级...", model_name, e)
    yield ("error", "所有模型都无法响应，请稍后再试。")


_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _sse(payload: dict) -> str:
    """把事件 dict 编码成一条 SSE 消息（data: JSON + 双换行）"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _sse_with_heartbeat(source, interval: float = 15.0):
    """给 SSE 流加心跳 + 断连取消：

    - 心跳：LLM/多 Agent 长时间无输出时，每 interval 秒补一行 SSE 注释 `: ping`，
      防止反向代理/浏览器把空闲连接当超时断掉；
    - 断连取消：客户端断开后外层生成器被取消 → finally 取消后台生产协程，
      后续的 LLM 调用 / 工具执行随之停止，不再白烧 token。
    """
    q: asyncio.Queue = asyncio.Queue()
    _done = object()

    async def pump():
        try:
            async for item in source:
                await q.put(item)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("SSE 生产异常：%s", e)
        finally:
            q.put_nowait(_done)

    task = asyncio.create_task(pump())
    metrics.gauge_inc("agentflow_sse_active")
    try:
        while True:
            try:
                item = await asyncio.wait_for(q.get(), timeout=interval)
            except asyncio.TimeoutError:
                yield ": ping\n\n"
                continue
            if item is _done:
                break
            yield item
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        metrics.gauge_dec("agentflow_sse_active")


def _sse_response(gen, heartbeat: bool = True) -> StreamingResponse:
    """统一 SSE 响应：加禁缓存/禁代理缓冲头 + 心跳包装"""
    source = _sse_with_heartbeat(gen) if heartbeat else gen
    return StreamingResponse(source, media_type="text/event-stream", headers=_SSE_HEADERS)


def _blocked_sse(reason: str) -> StreamingResponse:
    """安全护栏拦截输入时，推一条 SSE 让前端正常收尾（而非断流）"""

    async def gen():
        yield _sse({"type": "final", "content": reason})
        yield _sse({"type": "done"})

    return _sse_response(gen())


async def _read_json_object(request: Request) -> dict | None:
    """解析 JSON 请求体——非法 JSON / 非对象统一返回 None（避免畸形请求 500）"""
    try:
        body = await request.json()
    except Exception:
        return None
    return body if isinstance(body, dict) else None


def _invalid_message(msg: str, label: str = "消息") -> JSONResponse | None:
    """校验消息字段：必须是非空字符串且长度不超限。合法返回 None。"""
    if not isinstance(msg, str) or not msg.strip():
        return JSONResponse({"ok": False, "error": f"{label}为空"}, status_code=400)
    if len(msg) > MAX_MESSAGE_CHARS:
        return JSONResponse(
            {"ok": False, "error": f"{label}过长（上限 {MAX_MESSAGE_CHARS} 字符）"}, status_code=400
        )
    return None


def _invalid_session_id(session_id: str) -> JSONResponse | None:
    """校验会话 ID：不能超长/含控制字符（防 Redis key/DB 列膨胀与日志注入）。"""
    if len(_scoped_sid(session_id)) > MAX_SESSION_ID_CHARS:
        return JSONResponse(
            {
                "ok": False,
                "error": f"session_id 过长（含用户前缀上限 {MAX_SESSION_ID_CHARS} 字符）",
            },
            status_code=400,
        )
    if any(ord(ch) < 32 for ch in session_id):
        return JSONResponse({"ok": False, "error": "session_id 包含非法控制字符"}, status_code=400)
    return None


def _validate_startup_security(host: str) -> None:
    """启动前安全守卫（fail-closed）：对外监听且未启用任何鉴权 → 拒绝启动。

    鉴权来源包括 API_AUTH_KEY 与多用户 API_TOKENS（auth_enabled() 统一判断）——
    只检查 api_auth_key 会导致"只配了 API_TOKENS 的部署无法启动"。
    """
    loopback_hosts = {"127.0.0.1", "localhost", "::1"}
    if host not in loopback_hosts and not auth_enabled():
        logger.critical(
            "拒绝启动：HOST=%s 对外监听但未配置 API_AUTH_KEY / API_TOKENS——任何人可匿名调用 "
            "execute_code 执行任意代码。请配置令牌或改回 HOST=127.0.0.1",
            host,
        )
        raise SystemExit(1)

    if not auth_enabled():
        logger.warning(
            "未配置 API_AUTH_KEY / API_TOKENS——服务无鉴权运行。默认仅监听 127.0.0.1（本机），"
            "且含 execute_code（任意代码执行）。公网部署务必显式设置 HOST=0.0.0.0 "
            "并同时配置令牌，否则任何人可匿名执行代码！"
        )


app = FastAPI(title="AgentFlow")
# FastAPI() 创建 Web 应用——"开一家店"
# title 显示在自动生成的 API 文档页面（/docs）上


# ====== Day 21 + 加固：认证 + 限流中间件 ======
@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """多用户令牌认证（API_TOKENS / API_AUTH_KEY）+ 每用户滑动窗口限流"""
    path = request.url.path
    # 首页 + API 文档 + 健康检查放行（容器健康检查无法带鉴权头）
    if path in _AUTH_WHITELIST:
        return await call_next(request)

    # ---- 1. 认证：解析 Bearer token → 用户名 ----
    tokens = load_tokens()
    user = "anonymous"
    if tokens:
        auth = request.headers.get("Authorization", "")
        user = authenticate(auth)
        if user is None:
            # 带错密钥来敲门——短时间大量 401 就是有人在暴力试探，日志留档
            client_host = _client_ip(request)
            metrics.inc("agentflow_auth_failures_total")
            logger.warning("认证失败：%s 访问 %s（401）", client_host, path)
            return JSONResponse({"ok": False, "error": "无效的 API Key"}, status_code=401)

    # ---- 2. 限流：按用户维度（未启用认证时按客户端 IP）----
    client_host = _client_ip(request)
    rate_key = user if user != "anonymous" else f"anon:{client_host}"
    _rate_limiter.limit = config.rate_limit_per_minute  # 运行时读取配置（测试/调整即时生效）
    if not _rate_limiter.allow(rate_key):
        metrics.inc("agentflow_rate_limited_total")
        logger.warning("限流触发：%s 访问 %s（429）", user, path)
        return JSONResponse(
            {"ok": False, "error": "请求过于频繁，请稍后再试"},
            status_code=429,
            headers={"Retry-After": "60"},
        )

    # ---- 3. 把用户名放进 contextvar：下游做会话隔离 / 日志 / /me ----
    token = current_user_var.set(user)
    try:
        return await call_next(request)
    finally:
        current_user_var.reset(token)


# call_next(request) = 把请求交给下一个处理者——路由函数（chat_endpoint 等）
# 如果返回 JSONResponse 就不继续往下走了，直接返回给浏览器。


# ====== Day 25：请求日志中间件 ======
# 为什么写在 auth_middleware 的【下面】却先执行？
#   Starlette 的中间件是"洋葱模型"：后注册的包在最外层。
#   请求进来：log_middleware（外）→ auth_middleware（内）→ 路由函数
#   响应出去：路由函数 → auth_middleware → log_middleware
#   所以 log_middleware 必须后注册（代码在下面）——
#   这样连 auth 拒绝的 401 响应也会被它记录，一个请求都不漏。
@app.middleware("http")
async def log_middleware(request: Request, call_next):
    """记录每个 HTTP 请求：方法、路径、状态码、耗时（并给整条链路打上 request_id）"""
    request_id = uuid.uuid4().hex[:8]
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed = (time.perf_counter() - start) * 1000
        metric_path = _metric_path(request)
        metrics.inc(
            "agentflow_http_requests_total",
            {"method": request.method, "path": metric_path, "status": "500"},
        )
        metrics.observe(
            "agentflow_http_request_duration_seconds",
            elapsed / 1000,
            {"method": request.method, "path": metric_path},
        )
        logger.exception("%s %s → 未捕获异常（%.1fms）", request.method, request.url.path, elapsed)
        raise
    finally:
        request_id_var.reset(token)
    elapsed = (time.perf_counter() - start) * 1000
    metric_path = _metric_path(request)
    metrics.inc(
        "agentflow_http_requests_total",
        {
            "method": request.method,
            "path": metric_path,
            "status": str(response.status_code),
        },
    )
    metrics.observe(
        "agentflow_http_request_duration_seconds",
        elapsed / 1000,
        {"method": request.method, "path": metric_path},
    )
    logger.info(
        "%s %s → %d（%.1fms）", request.method, request.url.path, response.status_code, elapsed
    )
    return response


# 注意：/chat 是 SSE 流式响应——这里的耗时是"响应头返回"的时间（首包时间），
# 不是整条流推完的时间。流式接口的完整耗时要看 ReAct 循环里的日志。


# ====== 首页（前端页面从 static/index.html 提供） ======
_STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", response_class=HTMLResponse)
async def home():
    """返回前端页面——HTML/CSS/JS 抽到 static/index.html，和 Python 代码解耦"""
    return HTMLResponse((_STATIC_DIR / "index.html").read_text(encoding="utf-8"))


# ====== 聊天接口（SSE 流式推送）—— 后端核心！ ======
@app.post("/chat")
# @app.post("/chat") = 装饰器：浏览器 POST /chat 时执行这个函数
# 用户点发送 → 前端 fetch('/chat', {body: ...}) → 这个函数被调用
async def chat_endpoint(request: Request):
    # ^^^^^                      ^^^^^^^^^^^^^^^^
    # async def = 异步函数        FastAPI 的请求对象（前端发的所有数据都在里面）
    """接收用户消息，调用统一 ReAct 引擎，用 SSE 流式推送结果"""

    # ====== 解析与校验请求 ======
    body = await _read_json_object(request)
    if body is None:
        return JSONResponse({"ok": False, "error": "请求体必须是合法的 JSON 对象"}, status_code=400)
    user_input = body.get("message", "")
    session_id = body.get("session_id", "") or ""
    if not isinstance(session_id, str):
        session_id = ""
    invalid_sid = _invalid_session_id(session_id)
    if invalid_sid:
        return invalid_sid

    # 空消息 / 超长消息直接拒绝——避免空输入或超长输入跑完整 LLM 循环
    invalid = _invalid_message(user_input)
    if invalid:
        return invalid

    # ---- 输入护栏 + 会话锁定（与 Agent.chat 共用同一套判定；状态可外置 Redis） ----
    if config.guard_enabled:
        blocked_msg = _check_input_guard(user_input, session_id)
        if blocked_msg:
            logger.warning("输入被护栏拦截：%s", blocked_msg)
            return _blocked_sse(blocked_msg)

    logger.info("收到聊天请求：长度 %d 字符", len(user_input))

    # ====== 异步生成器：把统一引擎的事件流序列化成 SSE ======
    async def stream():
        yield _sse({"type": "start"})
        try:
            # 同一会话串行：先本地 asyncio.Lock，再跨 worker 的 Redis 分布式锁
            async with _get_session_lock(session_id):
                dist_lock = RedisLock(
                    f"sessionlock:{_scoped_sid(session_id)}",
                    ttl_ms=SESSION_LOCK_TTL_MS,
                    wait_timeout=SESSION_LOCK_WAIT_SECONDS,
                )
                if not await dist_lock.acquire():
                    yield _sse(
                        {"type": "final", "content": "该会话正在处理上一条消息，请稍后再试。"}
                    )
                    return
                mem = None
                try:
                    # 按会话取独立记忆（MySQL 模式加载可能要读库，放线程里避免阻塞事件循环）
                    mem = await asyncio.to_thread(get_session_memory, session_id)
                    # 多 worker 共享：刷新该会话在 Redis 里的最新对话快照
                    await asyncio.to_thread(_refresh_memory_from_cache, mem, session_id)
                    # 统一 ReAct 引擎——和 Agent.chat 同一份代码，工具授权/护栏行为不再漂移
                    async for event in react_stream(
                        mem,
                        user_input,
                        name="server",
                        allowed_tools=_web_allowed_tools(),  # WEB_ALLOWED_TOOLS 白名单；留空=全部工具
                        stream_llm=_stream_llm,
                        enable_guard=config.guard_enabled,
                        input_guard=False,  # 上面已用同一个 session_guard 检查过
                    ):
                        yield _sse(event)
                finally:
                    # 成功/异常/断连都回写最新快照并释放分布式锁（极端崩溃由锁 TTL 兜底）
                    if mem is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(_persist_snapshot, mem, session_id)
                    with contextlib.suppress(Exception):
                        await dist_lock.release()
        except Exception as e:
            logger.error("SSE 流异常：%s", e)
            yield _sse({"type": "final", "content": f"处理中断：{e}"})
        finally:
            # 无论成功/失败都补一个 done——前端靠它解锁输入框
            yield _sse({"type": "done"})

    return _sse_response(stream())


@app.get("/me")
async def me():
    """当前登录用户（token 有效性校验 / 前端显示用户名）"""
    return {"ok": True, "user": current_user_var.get(), "auth_enabled": auth_enabled()}


@app.get("/metrics")
async def metrics_endpoint():
    """Prometheus 文本格式指标（需鉴权，避免对外泄露内部流量/成本信息）"""
    return PlainTextResponse(
        metrics.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8"
    )


@app.get("/chat/history")
async def chat_history(session_id: str = ""):
    """返回某会话的历史对话（user/assistant 文本），供前端刷新后恢复聊天记录"""
    invalid_sid = _invalid_session_id(session_id)
    if invalid_sid:
        return invalid_sid
    sid = session_id or "default"
    scoped = _scoped_sid(session_id)
    # 优先读 Redis 共享会话快照（可能由其他 worker 写入）；不可用/无缓存时回退本地记忆
    source = await asyncio.to_thread(load_session, scoped)
    if source is None:
        with _sessions_lock:
            entry = _sessions.get(scoped)
        source = entry[0].messages if entry is not None else None
    # MySQL 模式重启/换 worker 后：本地记忆为空且 Redis 无快照 → 从库里恢复
    if source is None and config.memory_storage == "mysql":
        try:
            from db import load_messages

            source = await asyncio.to_thread(load_messages, scoped)
        except Exception as e:
            logger.warning("历史会话从 MySQL 恢复失败（session=%s）：%s", sid, e)
            source = []
    source = source or []
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in source
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    return {"ok": True, "session_id": sid, "messages": messages}


# ====== Day 36：多 Agent 协作接口 ======
@app.post("/orchestrate")
async def orchestrate_endpoint(request: Request):
    """多 Agent 协作入口——调度器拆任务 + 并行分派 + 汇总"""
    body = await _read_json_object(request)
    if body is None:
        return JSONResponse({"ok": False, "error": "请求体必须是合法的 JSON 对象"}, status_code=400)
    user_input = body.get("message", "")
    session_id = body.get("session_id", "") or ""
    if not isinstance(session_id, str):
        session_id = ""
    invalid_sid = _invalid_session_id(session_id)
    if invalid_sid:
        return invalid_sid
    invalid = _invalid_message(user_input)
    if invalid:
        return invalid

    # 输入护栏：多 Agent 路径同样拦截注入（与 /chat 共用会话锁定 + Redis 状态）
    if config.guard_enabled:
        blocked_msg = _check_input_guard(user_input, session_id)
        if blocked_msg:
            return _blocked_sse(blocked_msg)

    async def stream():
        orch = Orchestrator()
        try:
            result = await orch.run(user_input)
            yield _sse({"type": "final", "content": result})
        except Exception as e:
            logger.error("Orchestrator 异常：%s", e)
            yield _sse({"type": "error", "content": f"调度失败：{e}"})
        yield _sse({"type": "done"})

    return _sse_response(stream())


# ====== Day 41：二手交易风险评估 ======
@app.post("/fraud/check")
async def fraud_check_endpoint(request: Request):
    """二手交易信息风险评估——search + analyze + audit 三 Agent 并行"""
    body = await _read_json_object(request)
    if body is None:
        return JSONResponse({"ok": False, "error": "请求体必须是合法的 JSON 对象"}, status_code=400)
    user_input = body.get("message", "")
    session_id = body.get("session_id", "") or ""
    if not isinstance(session_id, str):
        session_id = ""
    invalid_sid = _invalid_session_id(session_id)
    if invalid_sid:
        return invalid_sid
    invalid = _invalid_message(user_input, label="信息")
    if invalid:
        return invalid

    # 输入护栏：防骗流水线同样拦截注入（与 /chat 共用会话锁定 + Redis 状态）
    if config.guard_enabled:
        blocked_msg = _check_input_guard(user_input, session_id)
        if blocked_msg:
            return _blocked_sse(blocked_msg)

    async def stream():
        try:
            # 流式事件：phase（各阶段进度）→ final（文本报告 + 结构化 data）→ done
            async for event in assess_listing_stream(user_input):
                yield _sse(event)
        except Exception as e:
            logger.error("防骗流水线异常：%s", e)
            yield _sse({"type": "error", "content": f"风险评估失败：{e}"})
        yield _sse({"type": "done"})

    return _sse_response(stream())


@app.post("/fraud/feedback")
async def fraud_feedback_endpoint(request: Request):
    """防骗结果反馈闭环：用户点"判断有误" → 追加写入 data/feedback.jsonl 待复核"""
    body = await _read_json_object(request)
    if body is None:
        return JSONResponse({"ok": False, "error": "请求体必须是合法的 JSON 对象"}, status_code=400)
    message = body.get("message", "")
    feedback_type = body.get("feedback", "")
    if not isinstance(message, str) or not message.strip():
        return JSONResponse({"ok": False, "error": "反馈缺少原始信息"}, status_code=400)
    if len(message) > MAX_MESSAGE_CHARS:
        return JSONResponse(
            {"ok": False, "error": f"反馈信息过长（上限 {MAX_MESSAGE_CHARS} 字符）"},
            status_code=400,
        )
    if feedback_type not in ALLOWED_FEEDBACK:
        return JSONResponse(
            {"ok": False, "error": f"feedback 必须是 {sorted(ALLOWED_FEEDBACK)} 之一"},
            status_code=400,
        )
    record = save_feedback(
        {
            "message": message,
            "predicted_level": body.get("predicted_level", ""),
            "feedback": feedback_type,
            "note": body.get("note", ""),
        }
    )
    return {"ok": True, "id": record["id"]}


# ====== RAG 文档上传 ======
@app.post("/rag/upload")
async def rag_upload(request: Request):
    """上传文本到知识库（启用认证时仅管理员可写；未启用认证的本机模式放行）"""
    if auth_enabled() and not is_admin():
        return JSONResponse({"ok": False, "error": "需要管理员权限才能上传知识库"}, status_code=403)
    body = await _read_json_object(request)
    if body is None:
        return JSONResponse({"ok": False, "error": "请求体必须是合法的 JSON 对象"}, status_code=400)
    text = body.get("text", "")
    source = body.get("source", "上传文档")

    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "内容为空"}
    if len(text) > 200_000:
        return {"ok": False, "error": "内容过长（上限 200000 字符）"}
    if not isinstance(source, str):
        source = "上传文档"
    if config.rag_max_chunks > 0 and len(rag.chunks) >= config.rag_max_chunks:
        return {"ok": False, "error": f"知识库已达容量上限（{config.rag_max_chunks} 块）"}

    # model.encode 是 CPU 密集操作——放到独立线程执行，避免阻塞事件循环。
    # 容量上限在 ingest 持锁时再校验一次：上面的预检查是快路径，
    # 并发上传或单次长文档会拆出多个块，必须防止总量冲过上限。
    try:
        count = await asyncio.to_thread(rag.ingest, text, source, config.rag_max_chunks)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "chunks": count, "total": len(rag.chunks)}


# ====== RAG 检索 ======
@app.get("/rag/search")
async def rag_search(q: str = ""):
    """搜索知识库"""
    if not q.strip():
        return {"ok": False, "error": "查询为空"}
    # model.encode 是 CPU 密集操作——放到独立线程执行，避免阻塞事件循环
    results = await asyncio.to_thread(rag.retrieve, q)
    return {"ok": True, "query": q, "results": results, "count": len(results)}


@app.get("/health")
async def health():
    """存活探针（liveness）：进程能响应即 up，不依赖外部组件（免鉴权）"""
    return {"ok": True, "status": "up"}


@app.get("/health/ready")
async def health_ready():
    """就绪探针（readiness）：检查必需/可选依赖，并区分 ready / degraded / not_ready。

    - MySQL：memory_storage=mysql 时是必需项（连不上 → 503 not_ready）
    - Redis：可选降级项（挂了业务仍可回源；状态 degraded，但 HTTP 仍 200）
    - LLM 配置：primary_model / base_url 非空即视为已配置（不实际调 LLM，避免探针花钱）
    """
    checks: dict = {}
    required_ok = True

    if config.memory_storage == "mysql":
        try:
            import db

            mysql_ok = await asyncio.to_thread(db.ping)
        except Exception as e:
            logger.warning("readiness: MySQL 检查失败：%s", e)
            mysql_ok = False
        checks["mysql"] = {"ok": mysql_ok, "required": True}
        required_ok = required_ok and mysql_ok
    else:
        checks["mysql"] = {"ok": True, "required": False, "mode": "memory"}

    if config.cache_enabled:
        try:
            import redis_cache

            redis_ok = await asyncio.to_thread(redis_cache.ping)
        except Exception:
            redis_ok = False
        checks["redis"] = {"ok": redis_ok, "required": False}
    else:
        checks["redis"] = {"ok": True, "required": False, "disabled": True}

    llm_ok = bool(config.primary_model and config.base_url)
    checks["llm"] = {"ok": llm_ok, "required": True, "model": config.primary_model}
    required_ok = required_ok and llm_ok

    degraded = any(not check["ok"] for check in checks.values())
    if not required_ok:
        status = "not_ready"
    elif degraded:
        status = "degraded"
    else:
        status = "ready"
    return JSONResponse(
        {"ok": required_ok, "status": status, "checks": checks},
        status_code=200 if required_ok else 503,
    )


# ====== 启动服务器 ======
if __name__ == "__main__":
    import uvicorn

    # uvicorn = ASGI 服务器（跑 FastAPI 的程序）

    logger.info(
        "AgentFlow 启动：http://%s:%d（日志级别 %s，日志目录 %s）",
        config.host,
        config.port,
        config.log_level,
        config.log_dir,
    )

    _validate_startup_security(config.host)

    uvicorn.run(app, host=config.host, port=config.port, access_log=False)
    #           ^^^   ^^^^^          ^^^^              ^^^^^^^^^^^^^^^^
    #           FastAPI 应用  0.0.0.0 = 监听所有网络接口  关掉 uvicorn 自带的请求日志
    #                          本机 + 局域网内其他设备都能访问
    #                          127.0.0.1 = 只有本机能访问
    #
    #           9000 = 服务的门牌号（端口）
    #           一台电脑跑多个服务，端口号区分它们
    #
    # access_log=False：uvicorn 默认每个请求打一行（uvicorn.access logger），
    # 我们的 log_middleware 也打一行且信息更全（带耗时）——
    # 两边都开 = 每个请求两行重复日志，所以关掉 uvicorn 那份。


# ====== Q&A 问答笔记 ======
#
# Q1: @app.get("/") 和 @app.post("/chat") 是什么？
# A1: 装饰器。把函数绑定到"访问这个路径"这件事上。
#     GET /  → 打开首页 → 执行 home() → 返回 HTML 网页
#     POST /chat → 发消息 → 执行 chat_endpoint() → 返回 SSE 流
#
# Q2: request.json() 是干什么的？
# A2: 把前端发来的 HTTP 请求体（JSON 字符串）转成 Python 字典。
#     前端发 '{"message": "你好"}' → request.json() → {"message": "你好"}
#
# Q3: .get(key, default) 和 [key] 有什么区别？
# A3: .get() key 不存在返回默认值，不报错。[key] key 不存在抛 KeyError。
#     用 .get() 防御——万一前端发错格式，程序继续跑。
#
# Q4: yield 和 return 的区别？
# A4: return → 一次性返回，函数结束。
#     yield  → 返回一条，函数暂停，下次从上一行继续推下一条。
#     SSE 流式推送靠 yield 实现——"边生成边推，不等到全完"
#
# Q26: 为什么 server.py 不再自己调 load_dotenv()？
# A26: config.py 被 import 时已经调过 load_dotenv()——它是项目中第一个被导入的模块。
#      重复调用虽然不报错（幂等），但冗余。server.py 和 agent.py 都已移除。
#
# Q27: 认证中间件为什么放行 /docs 和 /openapi.json？
# A27: /docs 是 FastAPI 自动生成的 API 文档页（Swagger UI），/openapi.json 是它的数据源。
#      不加白名单的话，打开 /docs 也会被要求登录——不方便调试。
#      只放行 GET /docs 无安全风险——它只是文档，不能操作数据。
#
# Q5: SSE 消息格式为什么是 "data: JSON\n\n"？
# A5: data: 是 SSE 协议的前缀，浏览器 EventSource 识别。
#     \n\n 双换行是消息分隔符，每条消息独立。
#     这是 W3C 标准，不是自己定的。
#
# Q6: StreamingResponse 是什么？
# A6: FastAPI 内置的流式响应类。传一个生成器，逐条读 yield 的内容，
#     通过 HTTP 连接持续推送给浏览器。media_type 告诉浏览器"这是 SSE 流"。
#
# Q7: agent.py 和 server.py 的 chat 逻辑一样吗？
# A7: 核心逻辑完全一样——构建 messages、调 AI、执行工具、第二轮总结。
#     区别只有输出方式：agent.py 用 print 打印，server.py 用 yield 推送 SSE。
#
# Q8: uvicorn.run(app, host="0.0.0.0", port=8000) 各参数什么意思？
# A8: app = FastAPI 应用。host="0.0.0.0" = 监听所有网卡（局域网可访问）。
#     port=8000 = 门牌号。0.0.0.0 vs 127.0.0.1：
#       127.0.0.1 → 只有本机能打开 localhost:8000
#       0.0.0.0   → 局域网内手机/其他电脑也能通过你的 IP 访问
#
# Q9: 这段 HTML 需要学吗？
# A9: 后端面试不需要。只需要知道三个部分：
#     <style>  = 颜色和布局（CSS）
#     <body>   = 输入框和按钮（HTML 结构）
#     <script> = 发消息到 /chat，接收 SSE 流（JavaScript 逻辑）
#
# Q10: server.py 和 agent.py 的消息格式为什么不同？
# A10: agent.py 的 msg 是 SDK 自己的对象类型，SDK 内部处理时自动转 JSON。
#      server.py 需要 json.dumps() 推给前端，json.dumps() 只认 Python 原生类型
#      (str/int/dict/list)，不认 SDK 自定义的 Pydantic 对象，必须手动拆成纯字典。
#
# Q11: 装饰器 @app.post("/chat") 的本质是什么？
# A11: 语法糖。等价于 chat_endpoint = app.post("/chat")(chat_endpoint)。
#      把函数注册到 FastAPI 路由表——"有人访问 /chat 就调用这个函数"。
#      /chat 是你自己起的名字，和前端 fetch('/chat') 里保持一致就行。
#
# Q12: 什么是闭包？stream() 为什么放在 chat_endpoint 里面？
# A12: 函数里面定义函数。内层 stream() 能访问外层 user_input（客人说了什么）。
#      放在外面就拿不到，因为每次请求 user_input 不一样。
#
# Q13: json.dumps() 和 json.loads() 分别是干嘛的？
# A13: json.dumps(dict) → Python 字典转 JSON 字符串（发出去时用）。
#      json.loads(str)  → JSON 字符串转 Python 字典（收到时用）。
#      记忆：dumps = dump string（转出），loads = load string（转入）。
#
# Q14: .format() 和 f-string 有什么区别？为什么这里用 .format()？
# A14: .format() 只有一个 {} 占位符，JSON 的 {} 原样保留，互不冲突。
#      f-string 的 {} 和 JSON 的 {} 是同一个符号，混在一起分不清。
#      你的 yield 行用 .format() 就是这个原因——避免花括号冲突。
#
# Q15: StreamingResponse 的两个参数分别是什么？
# A15: 第 1 个 stream() — 异步生成器对象（有括号！写成 stream 是函数本身，不对）。
#      第 2 个 media_type="text/event-stream" — 告诉浏览器"这是 SSE 流，按 data:\n\n 格式解析"。
#
# Q16: 每个 yield 推送了什么内容？
# A16: yield {"type":"start"}  → 对话开始，前端准备接收
#      yield {"type":"tool",...} → 调用了工具，前端显示工具卡片
#      yield {"type":"final",...} → 最终回答，前端显示在气泡里
#      yield {"type":"done"}   → 对话结束，前端解锁按钮
#      "type"是你和前端约定的暗号——名字可改，但前后端必须一致。
#
# Q17: 为什么要两轮调用 LLM？
# A17: 第一轮（带 tools）→ 决策"要不要用工具/用什么工具"。
#      工具执行后，第二轮（不带 tools）→ 总结"工具结果拿到了，现在回答"。
#      完整版 ReAct 会循环多轮——工具不够继续调。
#
# Q18: assistant 是什么？为什么必须有它？
# A18: 四种 role 之一（system/user/assistant/tool），代表 AI。
#      OpenAI 协议要求：每条 tool 消息前面必须有一条 assistant 消息说"我要调工具"。
#      没有 assistant 直接放 tool → API 报 400 错误。是格式要求，不是语义描述。
#
# Q19: 列表推导式里为什么 for 放在最后？
# A19: Python 语法：[操作 for 变量 in 列表]。从中间的 for 往左读。
#      [{"id": tc.id} for tc in msg.tool_calls]
#      等价于 for tc in msg.tool_calls: result.append({"id": tc.id})
#
# Q20: tool_calls 里的字段名是固定的吗？
# A20: 全是 OpenAI 定的：id/type/function/name/arguments 一个字母不能改。
#      路径 /chat 是自定义的——前者不能改，后者随便换。
#
# Q21: 整个 server.py 的设计逻辑是什么？
# A21: 开一家店（FastAPI）→ 贴铭牌（@app.post）→ 客人递纸条（request.json）
#      → 厨房做菜不能等全做完（StreamingResponse）→ 做一道上一道（yield）
#      → 每一步都给客人反馈（SSE data:）→ 客人吃完走人。每一步都解决前一步的问题。
#
# Q22: /rag/upload 用 POST，/rag/search 用 GET，为什么不同？
# A22: POST = 往服务器塞东西（上传文档）。GET = 从服务器取东西（搜索结果）。
#      POST 的参数在请求体里（JSON），GET 的参数在 URL 里（?q=关键词）。
#
# Q23: POST 和 GET 取参数的方式为什么不一样？
# A23: POST：body = await request.json() → body.get("text", "")。手动从请求体取。
#      GET：async def rag_search(q: str = "")。FastAPI 自动把 URL 参数 ?q=xxx 绑到函数参数 q 上。
#      GET 更简洁——FastAPI 看到函数参数名和 URL 参数名一样就自动绑定。
#
# Q24: return {"ok": True, "chunks": count} 是怎么变成 JSON 的？
# A24: FastAPI 看到你 return 一个字典，自动帮你转成 JSON 响应发回前端。
#      你不需要手动 json.dumps()——FastAPI 在底层帮你做了。
#      前端收到的是 {"ok": true, "chunks": 1}（JSON 格式）。
#
# Q25: {"ok": False, "error": "内容为空"} 是固定格式吗？
# A25: 不是。"ok" 和 "error" 都是你自己起的键名——你和前端之间的约定。
#      换成 {"success": false, "msg": "空的"} 也能跑，只要前端也跟着改。
#      但 ok/error 是业界常见写法——大家一看就懂。
#
# Q26: Day 25 的中间件"洋葱模型"是什么？（面试常考）
# A26: Starlette（FastAPI 底层）把多个中间件像洋葱一样一层包一层：
#      【后注册的在最外层】。请求从外往里穿，响应从里往外穿。
#      本项目：log_middleware 后注册（代码在下面）→ 在最外层 →
#      请求最先经过它、响应最后经过它——所以它能测出完整耗时，
#      连 auth_middleware 拒绝的 401 也会被记录。
#      如果反过来（log 先注册在内层），auth 拒绝的请求根本到不了 log——漏记。
#
# Q27: 为什么 /chat 的耗时日志只有几十 ms，但 AI 明明"想"了 10 秒？
# A27: /chat 返回的是 StreamingResponse——call_next() 在【响应头就绪】时就返回了，
#      流的内容（ReAct 循环）是之后才边生成边推的。
#      所以 log_middleware 记的是"首包时间"，不是全流时长。
#      想看完整耗时：看 ReAct step 日志的时间戳跨度。
#
# Q28: access_log=False 关掉了什么？为什么关？
# A28: uvicorn 内部有个叫 uvicorn.access 的 logger，默认每个请求打一行
#      （'127.0.0.1 - "POST /chat" 200'）。我们的 log_middleware 也打一行
#      且多了耗时字段——两边都开每个请求就有两行重复日志。关掉 uvicorn 的，
#      留自己的。uvicorn.error（启动/关闭信息）不受影响，保留。
