"""
Day 6：Web 服务 —— 把 Agent 变成网页（已更新 Q&A 21 条）
=========================================================
用 FastAPI 把之前命令行里的 Agent 变成浏览器可访问的网页服务。
前端（HTML）是装修，后端（/chat 接口 + SSE）是你的专业范围。
"""

import asyncio
import hmac
import json
import time

# time.perf_counter() → 高精度计时，log_middleware 里算每个请求的耗时
from fastapi import FastAPI, Request

# FastAPI              → Python 的 Web 框架，创建网页服务
# Request              → 请求对象，前端发来的所有数据
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

# HTMLResponse          → 返回网页
# StreamingResponse      → 返回持续推送的数据流（SSE）
# JSONResponse           → 返回 JSON 格式响应（如 401 认证失败）
from openai import OpenAI

from config import config
from fraud_pipeline import check_listing
from guard import InputGuard, OutputGuard
from logger import get_logger
from memory import ConversationMemory
from orchestrator import Orchestrator
from rag import rag
from tools import execute, get_all_schemas

logger = get_logger(__name__)
# __name__ = "server"（或 "__main__"，直接运行时）→ 挂在 agent 树下

client = OpenAI(
    api_key=config.api_key,
    base_url=config.base_url,
)


# ====== 会话记忆（按 session_id 隔离） ======
# 之前是单个全局 memory——所有用户的聊天都写进同一本日记，
# 用户 A 的上下文会串到用户 B，多个并发 SSE 还会同时写坏同一个列表。
# 改成"会话 → 独立记忆"的字典，并带 LRU 淘汰防止无限膨胀。
_sessions = {}  # session_id -> (ConversationMemory, last_active_ts)
_MAX_SESSIONS = 100


def _build_memory(sid: str) -> ConversationMemory:
    """构造会话记忆。

    memory 模式：直接新建空记忆（纯内存，重启丢失）。
    mysql 模式（Day 56）：从库恢复历史消息 + 挂持久化回调（新消息同步落库）。
    库里恢复失败时降级为内存记忆，不拖垮对话。
    """
    if config.memory_storage == "mysql":
        try:
            from db import init_db, load_messages, save_message

            init_db()
            mem = ConversationMemory(
                system_prompt=config.system_prompt,
                persist=save_message,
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
    sid = session_id or "default"
    entry = _sessions.get(sid)
    if entry is None:
        if len(_sessions) >= _MAX_SESSIONS:
            # 淘汰最久未访问的会话
            oldest = min(_sessions, key=lambda k: _sessions[k][1])
            del _sessions[oldest]
        _sessions[sid] = (_build_memory(sid), time.time())
        return _sessions[sid][0]
    _sessions[sid] = (entry[0], time.time())  # 刷新最近活跃时间
    return entry[0]


async def _stream_llm(messages, tools=None):
    """流式调用 LLM，产出两类事件：

    - ("delta", 文本增量)：边生成边推给前端，实现打字机效果
    - ("final", 完整消息 dict)：流结束后返回 {"content": str, "tool_calls": [...] or None}

    主模型在尚未产出任何文本前失败时，自动降级到备用模型；
    流中途失败无法降级（前端已看到部分内容），直接 yield ("error", 信息)。
    """
    models = [config.primary_model, config.backup_model]
    for model_name in models:
        emitted = False
        try:
            stream_obj = client.chat.completions.create(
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
            for chunk in stream_obj:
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
            yield ("final", {"content": "".join(content_parts), "tool_calls": tool_calls or None})
            return
        except Exception as e:
            if emitted:
                # 已经给前端推过内容，无法回退重来
                logger.error("模型 %s 流式中途失败：%s", model_name, e)
                yield ("error", f"模型响应中断：{e}")
                return
            logger.warning("模型 %s 流式调用失败：%s，尝试降级...", model_name, e)
    yield ("error", "所有模型都无法响应，请稍后再试。")


def _blocked_sse(reason: str) -> StreamingResponse:
    """安全护栏拦截输入时，推一条 SSE 让前端正常收尾（而非断流）"""

    async def gen():
        yield "data: {}\n\n".format(json.dumps({"type": "final", "content": reason}))
        yield "data: {}\n\n".format(json.dumps({"type": "done"}))

    return StreamingResponse(gen(), media_type="text/event-stream")


app = FastAPI(title="AgentFlow")
# FastAPI() 创建 Web 应用——"开一家店"
# title 显示在自动生成的 API 文档页面（/docs）上


# ====== Day 21：认证中间件 ======
@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """检查 API Key——除了首页，其他接口都要带 Authorization 头"""
    # 首页 + API 文档放行
    if request.url.path in ("/", "/docs", "/openapi.json"):
        return await call_next(request)
    # 没配密钥 → 跳过检查（开发环境友好）
    if not config.api_auth_key:
        return await call_next(request)
    # 检查 Authorization: Bearer <key>
    auth = request.headers.get("Authorization", "")
    expected = f"Bearer {config.api_auth_key}"
    # 用恒定时间比较（hmac.compare_digest）而非 != —— 防止时序侧信道暴力猜测密钥
    if not hmac.compare_digest(auth, expected):
        # WARNING：有人带错密钥来敲门——正常用户偶尔敲错没事，
        # 短时间大量 401 就是有人在暴力试探，日志留档才能发现
        client_host = request.client.host if request.client else "unknown"
        logger.warning("认证失败：%s 访问 %s（401）", client_host, request.url.path)
        return JSONResponse(
            {"ok": False, "error": "无效的 API Key"},
            status_code=401,
        )
    return await call_next(request)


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
    """记录每个 HTTP 请求：方法、路径、状态码、耗时"""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s → %d（%.1fms）", request.method, request.url.path, response.status_code, elapsed
    )
    return response


# 注意：/chat 是 SSE 流式响应——这里的耗时是"响应头返回"的时间（首包时间），
# 不是整条流推完的时间。流式接口的完整耗时要看 ReAct 循环里的日志。


# ====== 首页（前端内容——后端面试不需要深究） ======
@app.get("/", response_class=HTMLResponse)
# @app.get("/") = 装饰器，把函数绑定到"访问首页"这件事上
# 浏览器打开 http://localhost:8000 → 执行 home() → 返回下面的 HTML
async def home():
    return """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AgentFlow</title>
<style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
        background: #1a1a2e; color: #eee;
        font-family: system-ui, sans-serif;
        height: 100vh; display: flex; flex-direction: column;
    }
    header {
        background: #16213e; padding: 14px 20px;
        font-size: 18px; font-weight: 600; border-bottom: 1px solid #0f3460;
    }
    #chat {
        flex: 1; overflow-y: auto; padding: 16px;
        display: flex; flex-direction: column; gap: 10px;
    }
    .msg {
        max-width: 75%; padding: 10px 14px; border-radius: 8px;
        line-height: 1.5; white-space: pre-wrap; word-break: break-word;
        animation: fadeIn 0.3s;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } }
    .msg.user { align-self: flex-end; background: #0f3460; color: #fff; }
    .msg.ai { align-self: flex-start; background: #16213e; border: 1px solid #0f3460; }
    .msg.tool {
        align-self: flex-start; background: #1a1a2e;
        border: 1px solid #533483; font-size: 12px; color: #a0a0c0;
    }
    #input-area {
        background: #16213e; padding: 12px 16px; display: flex; gap: 8px;
        border-top: 1px solid #0f3460;
    }
    #input-area input {
        flex: 1; background: #1a1a2e; border: 1px solid #0f3460;
        border-radius: 6px; padding: 10px; color: #eee; font-size: 14px; outline: none;
    }
    #input-area button {
        background: #533483; color: #fff; border: none;
        border-radius: 6px; padding: 10px 18px; cursor: pointer; font-size: 14px;
    }
    /* ====== Day 21：登录框样式 ====== */
    #login-overlay {
        position: fixed; top: 0; left: 0; width: 100%; height: 100%;
        background: rgba(26,26,46,0.95); display: flex;
        align-items: center; justify-content: center; z-index: 100;
    }
    #login-box {
        background: #16213e; padding: 30px; border-radius: 10px;
        border: 1px solid #0f3460; text-align: center; min-width: 320px;
    }
    #login-box h2 { margin-bottom: 8px; font-size: 20px; }
    #login-box p { color: #a0a0c0; font-size: 13px; margin-bottom: 16px; }
    #login-box input {
        width: 100%; background: #1a1a2e; border: 1px solid #0f3460;
        border-radius: 6px; padding: 10px; color: #eee; font-size: 14px;
        outline: none; margin-bottom: 12px;
    }
    #login-box button {
        background: #533483; color: #fff; border: none;
        border-radius: 6px; padding: 10px 24px; cursor: pointer; font-size: 14px;
    }
    #login-error { color: #e0557a; font-size: 12px; margin-top: 8px; display: none; }
    /* ====== Day 42：防骗检查面板样式 ====== */
    #mode-bar { display: flex; gap: 4px; padding: 8px 16px 0; background: #16213e; }
    #mode-bar button {
        background: #1a1a2e; color: #a0a0c0; border: 1px solid #0f3460;
        padding: 6px 16px; border-radius: 6px 6px 0 0; cursor: pointer;
        font-size: 13px; border-bottom: none;
    }
    #mode-bar button.active { background: #1a1a2e; color: #e0a458; border-color: #533483; }
    .page { display: none; flex: 1; flex-direction: column; overflow: hidden; }
    .page.active { display: flex; }
    #fraud-page { padding: 16px; gap: 12px; }
    #fraud-page textarea {
        width: 100%; height: 120px; background: #1a1a2e;
        border: 1px solid #0f3460; border-radius: 8px; padding: 12px;
        color: #eee; font-size: 14px; resize: vertical; outline: none;
        font-family: system-ui, sans-serif;
    }
    #fraud-page textarea:focus { border-color: #533483; }
    #fraud-actions { display: flex; gap: 8px; align-items: center; }
    #fraud-actions button {
        background: #533483; color: #fff; border: none;
        border-radius: 6px; padding: 10px 24px; cursor: pointer; font-size: 14px;
    }
    #fraud-actions button:disabled { opacity: 0.5; cursor: not-allowed; }
    #fraud-result {
        flex: 1; overflow-y: auto; background: #1a1a2e;
        border: 1px solid #0f3460; border-radius: 8px; padding: 14px;
        font-size: 13px; line-height: 1.6; white-space: pre-wrap; word-break: break-word;
        min-height: 100px;
    }
    #fraud-result .phase {
        color: #e0a458; font-weight: 600; margin-top: 8px;
    }
    #fraud-result .fraud-line { margin: 2px 0; }
</style>
<!-- 以上 <style> 是 CSS——控制颜色和布局。后端面试不问。 -->
</head>
<body>
<!-- ====== Day 21：登录框 ====== -->
<div id="login-overlay">
    <div id="login-box">
        <h2>AgentFlow</h2>
        <p>请输入 API Key 以继续</p>
        <input id="loginKey" type="password" placeholder="API Key" autofocus>
        <button id="loginBtn">进入</button>
        <div id="login-error">API Key 无效，请重试</div>
    </div>
</div>
<header>AgentFlow — 我的 AI 助手</header>
<div id="mode-bar">
    <button id="tab-chat" class="active" onclick="switchMode('chat')">对话</button>
    <button id="tab-fraud" onclick="switchMode('fraud')">防骗检查</button>
</div>

<!-- ====== 对话页面 ====== -->
<div id="chat-page" class="page active">
    <div id="chat">
        <div class="msg ai">你好！我能计算、搜索、执行代码。试试问我问题吧！</div>
    </div>
    <div id="input-area">
        <input id="userInput" placeholder="输入消息，按 Enter 发送..." autofocus>
        <button id="sendBtn">发送</button>
    </div>
</div>

<!-- ====== Day 42：防骗检查页面 ====== -->
<div id="fraud-page" class="page">
    <textarea id="fraudInput" placeholder="粘贴二手交易信息，例如：
iPhone 14 128GB 9成新，电池92%，箱说齐全，
走闲鱼交易，价格3800元。"></textarea>
    <div id="fraud-actions">
        <button id="fraudBtn" onclick="checkFraud()">开始检查</button>
        <span id="fraudStatus" style="color:#a0a0c0;font-size:12px;"></span>
    </div>
    <div id="fraud-result">等待输入二手信息...</div>
</div>
<script>
// ====== Day 21：认证逻辑 ======
let apiKey = sessionStorage.getItem('apiKey') || '';

// 会话 ID：服务端按它隔离对话记忆（不同用户/浏览器互不串号）
// crypto.randomUUID 只在安全上下文可用（localhost / HTTPS），否则用回退方案
let sessionId = sessionStorage.getItem('sessionId') || (
    (crypto.randomUUID && crypto.randomUUID()) ||
    's-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10)
);
sessionStorage.setItem('sessionId', sessionId);

const loginOverlay = document.getElementById('login-overlay');
const loginKey = document.getElementById('loginKey');
const loginBtn = document.getElementById('loginBtn');
const loginError = document.getElementById('login-error');

// 没密钥 → 显示登录框；有密钥 → 隐藏登录框
function updateUI() {
    if (apiKey) {
        loginOverlay.style.display = 'none';
    } else {
        loginOverlay.style.display = 'flex';
        loginKey.focus();
    }
}

loginBtn.addEventListener('click', () => {
    apiKey = loginKey.value.trim();
    if (apiKey) {
        sessionStorage.setItem('apiKey', apiKey);
        updateUI();
    }
});
loginKey.addEventListener('keydown', e => {
    if (e.key === 'Enter') loginBtn.click();
});

updateUI();
if (apiKey) loginKey.value = apiKey;

// ====== 模式切换 ======
function switchMode(mode) {
    document.querySelectorAll('#mode-bar button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    if (mode === 'chat') {
        document.getElementById('tab-chat').classList.add('active');
        document.getElementById('chat-page').classList.add('active');
        document.getElementById('userInput').focus();
    } else {
        document.getElementById('tab-fraud').classList.add('active');
        document.getElementById('fraud-page').classList.add('active');
    }
}

// ====== 对话功能 ======
const chatBox = document.getElementById('chat');
const input = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
let sending = false;

function addMsg(role, text, cls) {
    const div = document.createElement('div');
    div.className = 'msg ' + (cls || role);
    div.textContent = text;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
    return div;
}

async function send() {
    const text = input.value.trim();
    if (!text || sending) return;
    sending = true;
    input.value = '';
    sendBtn.disabled = true;
    addMsg('user', text);

    try {
        const res = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': 'Bearer ' + apiKey,
            },
            body: JSON.stringify({ message: text, session_id: sessionId }),
        });
        if (res.status === 401) {
            sessionStorage.removeItem('apiKey');
            apiKey = '';
            updateUI();
            loginError.style.display = 'block';
            sending = false;
            sendBtn.disabled = false;
            return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        let finalDiv = null;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            const lines = buf.split('\\n');
            buf = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                try {
                    const d = JSON.parse(line.slice(6));
                    if (d.type === 'tool') {
                        addMsg('tool', '工具：' + d.tool + '\\n' + d.result, 'tool');
                    } else if (d.type === 'delta') {
                        // 流式增量：追加到当前回答气泡（打字机效果）
                        finalDiv = finalDiv || addMsg('ai', '');
                        finalDiv.textContent += d.content;
                    } else if (d.type === 'final') {
                        finalDiv = finalDiv || addMsg('ai', d.content);
                        finalDiv.textContent = d.content;
                    }
                } catch(e) {}
            }
            chatBox.scrollTop = chatBox.scrollHeight;
        }
    } catch(e) {
        addMsg('ai', '错误：无法连接服务器');
    }
    sending = false;
    sendBtn.disabled = false;
    input.focus();
}

input.addEventListener('keydown', e => {
    if (e.key === 'Enter') send();
});
sendBtn.addEventListener('click', send);

// ====== Day 42：防骗检查 ======
const fraudInput = document.getElementById('fraudInput');
const fraudBtn = document.getElementById('fraudBtn');
const fraudResult = document.getElementById('fraud-result');
const fraudStatus = document.getElementById('fraudStatus');
let checking = false;

async function checkFraud() {
    const text = fraudInput.value.trim();
    if (!text || checking) return;

    checking = true;
    fraudBtn.disabled = true;
    fraudStatus.textContent = '正在分析中...';
    fraudResult.innerHTML =
        '<span class="phase">[1/3] search Agent 正在搜索商品市场行情...</span>';

    try {
        const res = await fetch('/fraud/check', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': 'Bearer ' + apiKey,
            },
            body: JSON.stringify({ message: text }),
        });
        if (res.status === 401) {
            sessionStorage.removeItem('apiKey');
            apiKey = '';
            updateUI();
            checking = false;
            fraudBtn.disabled = false;
            fraudStatus.textContent = '';
            return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            const lines = buf.split('\\n');
            buf = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                try {
                    const d = JSON.parse(line.slice(6));
                    if (d.type === 'final') {
                        // 分段展示。用 textContent + createElement 而不是 innerHTML——
                        // LLM 输出不可信，直接插 HTML 会引入 XSS（模型可被诱导输出 <script>）。
                        fraudResult.textContent = '';
                        for (const line of d.content.split('\\n')) {
                            const m = line.match(/^【(search|analyze|audit)】/);
                            const div = document.createElement('div');
                            if (m) {
                                const label = {search: '搜索 Agent', analyze: '分析 Agent', audit: '审计 Agent'}[m[1]];
                                div.className = 'phase';
                                div.textContent = '[' + label + ']';
                                fraudResult.appendChild(div);
                                const rest = line.slice(m[0].length);
                                if (rest) {
                                    const sub = document.createElement('div');
                                    sub.className = 'fraud-line';
                                    sub.textContent = rest;
                                    fraudResult.appendChild(sub);
                                }
                            } else {
                                div.className = 'fraud-line';
                                div.textContent = line;
                                fraudResult.appendChild(div);
                            }
                        }
                        fraudStatus.textContent = '分析完成';
                    } else if (d.type === 'done') {
                        fraudStatus.textContent = '分析完成';
                    } else if (d.type === 'error') {
                        fraudResult.textContent = '错误：' + d.content;
                        fraudStatus.textContent = '分析失败';
                    }
                } catch(e) {}
            }
        }
    } catch(e) {
        fraudResult.textContent = '错误：无法连接服务器';
        fraudStatus.textContent = '';
    }
    checking = false;
    fraudBtn.disabled = false;
}

fraudInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && e.ctrlKey) checkFraud();
});
</script>
</body>
</html>
"""


# ====== 聊天接口（SSE 流式推送）—— 后端核心！ ======
@app.post("/chat")
# @app.post("/chat") = 装饰器：浏览器 POST /chat 时执行这个函数
# 用户点发送 → 前端 fetch('/chat', {body: ...}) → 这个函数被调用
async def chat_endpoint(request: Request):
    # ^^^^^                      ^^^^^^^^^^^^^^^^
    # async def = 异步函数        FastAPI 的请求对象（前端发的所有数据都在里面）
    """接收用户消息，调用 Agent 处理，用 SSE 流式推送结果"""

    # ====== 解析请求 ======
    body = await request.json()
    user_input = body.get("message", "")
    session_id = body.get("session_id", "")

    # 空消息直接拒绝——避免空输入还跑完整 LLM 循环（与 /orchestrate 一致）
    if not user_input.strip():
        return JSONResponse({"ok": False, "error": "消息为空"}, status_code=400)

    # ---- 输入护栏：拦截 prompt 注入 / 越狱 ----
    if config.guard_enabled:
        input_check = InputGuard.scan(user_input)
        if input_check.blocked:
            logger.warning("输入被护栏拦截：risk=%s", input_check.risk_level)
            return _blocked_sse(f"[输入已被安全护栏拦截] 风险等级: {input_check.risk_level}")

    logger.info("收到聊天请求：%.50s", user_input)
    # %.50s = 只取前 50 个字符——日志要摘要不要全文，
    # 用户贴一篇 5000 字的文章进来，日志不能跟着膨胀 5000 字

    # ====== 异步生成器（核心引擎） ======
    async def stream():
        # 函数里定义函数 → 闭包。内层 stream() 能访问外层 user_input。
        # stream() 是一个异步生成器——用 yield 一条一条推送数据，而不是一次性返回。

        # ====== 推送 1：开始信号 ======
        yield "data: {}\n\n".format(json.dumps({"type": "start"}))
        # yield = 推一条给前端，然后暂停，等下一条好了再推。
        # 和 return 的区别：
        #   return → 返回后函数结束，后面代码不执行
        #   yield  → 返回后函数"待机"，下次从上一行继续
        #
        # SSE 消息格式：data: JSON内容\n\n
        #   data: → 前缀，浏览器识别
        #   \n\n  → 双换行，SSE 协议的消息分隔符
        #
        # .format() 而不是 f-string 的原因：
        #   JSON 里也是 {}，f-string 会混淆。.format() 只有一个占位符 {}。

        # ====== 整体异常兜底 ======
        # LLM 可能返回畸形结构（如 tool_calls 缺 function 字段）、工具可能抛意外异常。
        # 不兜底的话 SSE 会静默断流，前端永远等不到 done 信号。这里统一捕获，
        # 异常时推 error + done 让前端正常收尾；成功路径的 done 也统一由 finally 发，
        # 保证"有 start 就一定有 done"。
        try:
            # ====== 按会话取独立记忆（不同用户互不串号） ======
            mem = get_session_memory(session_id)
            mem.add_user_message(user_input)

            # ====== 完整版 ReAct 循环（和 agent.py 一致） ======
            max_steps = config.max_steps
            step = 0

            while step < max_steps:
                step += 1
                logger.info("ReAct step %d/%d", step, max_steps)

                tools = get_all_schemas()

                # 流式调用 LLM：delta 事件实时推给前端（打字机），final 拿到完整消息
                final_msg = None
                async for kind, payload in _stream_llm(mem.get_messages(), tools):
                    if kind == "delta":
                        yield "data: {}\n\n".format(
                            json.dumps({"type": "delta", "content": payload})
                        )
                    elif kind == "error":
                        yield "data: {}\n\n".format(
                            json.dumps({"type": "final", "content": payload})
                        )
                        return
                    elif kind == "final":
                        final_msg = payload

                if final_msg is None:
                    # 主备模型全挂
                    yield "data: {}\n\n".format(
                        json.dumps({"type": "final", "content": "所有模型都无法响应，请稍后再试。"})
                    )
                    return

                # 不需要工具 → 文本已通过 delta 流式展示，这里对完整文本做输出护栏校验
                if not final_msg["tool_calls"]:
                    final_text = final_msg["content"] or ""
                    if config.guard_enabled:
                        output_check = OutputGuard.scan(final_text)
                        final_text = (
                            "[输出已被安全护栏拦截]"
                            if output_check.blocked
                            else output_check.sanitized
                        )
                    mem.add_assistant_message(final_text)
                    # 用护栏处理后的完整文本覆盖前端展示（PII 已脱敏 / 有害内容已拦截）
                    yield "data: {}\n\n".format(
                        json.dumps({"type": "final", "content": final_text})
                    )
                    return

                # 需要工具 → 写入记忆并逐个执行
                tool_calls_list = final_msg["tool_calls"]
                mem.add_assistant_message(final_msg["content"] or "", tool_calls_list)

                # 逐个执行工具
                for tc in tool_calls_list:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except (json.JSONDecodeError, TypeError):
                        logger.warning(
                            "工具 %s 参数解析失败：%s", name, tc["function"]["arguments"]
                        )
                        result = f"工具参数解析失败：{tc['function']['arguments']}"
                    else:
                        # 在独立线程里执行工具——事件循环线程里不能 asyncio.run()
                        result = await asyncio.to_thread(execute, name, **args)

                    yield "data: {}\n\n".format(
                        json.dumps(
                            {
                                "type": "tool",
                                "tool": name,
                                "result": result,
                            }
                        )
                    )

                    mem.add_tool_result(tc["id"], result)
                # 循环继续——AI 看到工具结果后决定是否还需要更多工具

            yield "data: {}\n\n".format(
                json.dumps({"type": "final", "content": "达到最大步数，暂时无法完成。"})
            )
        except Exception as e:
            logger.error("SSE 流异常：%s", e)
            yield "data: {}\n\n".format(json.dumps({"type": "final", "content": f"处理中断：{e}"}))
        finally:
            # 无论成功/失败都补一个 done——前端靠它解锁输入框
            yield "data: {}\n\n".format(json.dumps({"type": "done"}))

    # ====== 返回 SSE 流 ======
    return StreamingResponse(stream(), media_type="text/event-stream")
    # StreamingResponse  = FastAPI 内置的流式响应类
    # stream()           = 调用异步生成器（注意括号！调用后返回生成器对象）
    # media_type=        = 告诉浏览器：这不是普通 HTML，是 SSE 事件流
    #                      浏览器按 data: 前缀和 \n\n 分隔符解析每条消息


# ====== Day 36：多 Agent 协作接口 ======
@app.post("/orchestrate")
async def orchestrate_endpoint(request: Request):
    """多 Agent 协作入口——调度器拆任务 + 并行分派 + 汇总"""
    body = await request.json()
    user_input = body.get("message", "")

    if not user_input.strip():
        return JSONResponse({"ok": False, "error": "消息为空"}, status_code=400)

    # 输入护栏：多 Agent 路径同样拦截注入
    if config.guard_enabled:
        input_check = InputGuard.scan(user_input)
        if input_check.blocked:
            return _blocked_sse(f"[输入已被安全护栏拦截] 风险等级: {input_check.risk_level}")

    async def stream():
        orch = Orchestrator()
        try:
            result = await orch.run(user_input)
            yield "data: {}\n\n".format(json.dumps({"type": "final", "content": result}))
        except Exception as e:
            logger.error("Orchestrator 异常：%s", e)
            yield "data: {}\n\n".format(json.dumps({"type": "error", "content": f"调度失败：{e}"}))
        yield "data: {}\n\n".format(json.dumps({"type": "done"}))

    return StreamingResponse(stream(), media_type="text/event-stream")


# ====== Day 41：二手交易风险评估 ======
@app.post("/fraud/check")
async def fraud_check_endpoint(request: Request):
    """二手交易信息风险评估——search + analyze + audit 三 Agent 并行"""
    body = await request.json()
    user_input = body.get("message", "")

    if not user_input.strip():
        return JSONResponse({"ok": False, "error": "信息为空"}, status_code=400)

    # 输入护栏：防骗流水线同样拦截注入
    if config.guard_enabled:
        input_check = InputGuard.scan(user_input)
        if input_check.blocked:
            return _blocked_sse(f"[输入已被安全护栏拦截] 风险等级: {input_check.risk_level}")

    async def stream():
        try:
            result = await check_listing(user_input)
            yield "data: {}\n\n".format(json.dumps({"type": "final", "content": result}))
        except Exception as e:
            logger.error("防骗流水线异常：%s", e)
            yield "data: {}\n\n".format(
                json.dumps({"type": "error", "content": f"风险评估失败：{e}"})
            )
        yield "data: {}\n\n".format(json.dumps({"type": "done"}))

    return StreamingResponse(stream(), media_type="text/event-stream")


# ====== RAG 文档上传 ======
@app.post("/rag/upload")
async def rag_upload(request: Request):
    """上传文本到知识库"""
    body = await request.json()
    text = body.get("text", "")
    source = body.get("source", "上传文档")

    if not text.strip():
        return {"ok": False, "error": "内容为空"}

    # model.encode 是 CPU 密集操作——放到独立线程执行，避免阻塞事件循环
    count = await asyncio.to_thread(rag.ingest, text, source)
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

    if not config.api_auth_key:
        logger.warning(
            "未配置 API_AUTH_KEY——服务无鉴权运行。默认仅监听 127.0.0.1（本机），"
            "且含 execute_code（任意代码执行）。公网部署务必显式设置 HOST=0.0.0.0 "
            "并同时配置 API_AUTH_KEY，否则任何人可匿名执行代码！"
        )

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
