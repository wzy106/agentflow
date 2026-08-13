"""
Day 3-5 + Day 11 + Day 36 + Day 51：Agent 核心 —— 完整版 ReAct 循环 + 多 Agent 支持
====================================================================================
Day 36 升级：Agent 从全局函数重构为类，每个实例拥有独立的记忆、工具集和 LLM 客户端。
Day 51 升级：集成安全护栏（输入检测 + 输出审核 + 会话追踪）。
"""

import json
import time

from openai import OpenAI

from config import config
from guard import InputGuard, OutputGuard, SessionGuard
from logger import get_logger
from memory import ConversationMemory
from tools import execute, get_schemas_for

logger = get_logger(__name__)

# 模块级共享 LLM client——所有 Agent 实例复用同一连接池。
# 否则每个 Agent / 每个请求各建一个 OpenAI()（各自开一个 httpx 连接池），
# 多 Agent 调度时一次请求会白白建 3-4 个连接池。
_shared_client = OpenAI(api_key=config.api_key, base_url=config.base_url)


class Agent:
    """一个能独立执行 ReAct 循环的 AI Agent。

    每个 Agent 实例拥有：
    - 自己的 LLM 客户端（独立的 API 连接）
    - 自己的对话记忆（互不污染的日记本）
    - 受限的工具集（只拿自己需要的工具，减少选择困难）

    用法：
        search_agent = Agent(name="search", allowed_tools=["web_search", "search_docs"])
        result = search_agent.chat("搜索 Python 最新版本")
    """

    def __init__(
        self,
        name="default",
        allowed_tools=None,
        system_prompt=None,
        temperature=None,
        max_tokens=None,
        enable_guard=None,
        client=None,
        model=None,
    ):
        self.name = name
        self.logger = get_logger(f"agent.{name}")
        # 不传 client 时复用模块级共享 client（单连接池），测试可注入 mock
        self.client = client or _shared_client
        # 不传 model 时用 config 主模型（默认场景）；eval_compare 切换 provider 时注入
        self.model = model or config.primary_model
        self.memory = ConversationMemory(system_prompt=system_prompt or config.system_prompt)
        self.allowed_tools = allowed_tools
        self.temperature = temperature if temperature is not None else config.temperature
        self.max_tokens = max_tokens if max_tokens is not None else config.max_tokens
        self.enable_guard = enable_guard if enable_guard is not None else config.guard_enabled
        self.session_guard = SessionGuard() if self.enable_guard else None

    def call_llm(self, messages, tools=None):
        """调用 LLM——主模型失败时自动降级到备用模型"""
        models = [self.model, config.backup_model]
        for model_name in models:
            try:
                kwargs = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "timeout": config.llm_timeout,  # 模型卡死时不再永久挂起
                }
                if tools:
                    kwargs["tools"] = tools
                start = time.perf_counter()
                response = self.client.chat.completions.create(**kwargs)
                elapsed = (time.perf_counter() - start) * 1000
                self.logger.info("[%s] LLM 调用成功：%s（%.0fms）", self.name, model_name, elapsed)
                return response
            except Exception as e:
                self.logger.warning("[%s] 模型 %s 失败：%s，尝试降级...", self.name, model_name, e)
        self.logger.error("[%s] 所有模型（%s）均调用失败", self.name, " → ".join(models))
        return None

    def chat(self, user_input: str) -> str:
        """完整版 ReAct 循环 + 对话记忆 + 安全护栏"""
        # ---- 输入护栏 ----
        if self.enable_guard:
            # 先查会话是否已被锁定（锁定状态在 record() 之外独立判断——
            # 否则触发锁定后，下一条正常消息会因计数回落而绕过锁）
            if self.session_guard.is_locked():
                return f"[会话已锁定] {self.session_guard.lock_reason}"
            input_check = InputGuard.scan(user_input)
            active = self.session_guard.record(input_check)
            if not active:
                return f"[会话已锁定] {self.session_guard.lock_reason}"
            if input_check.blocked:
                return f"[输入已被安全护栏拦截] 风险等级: {input_check.risk_level}"

        self.memory.add_user_message(user_input)

        max_steps = config.max_steps
        step = 0

        while step < max_steps:
            step += 1
            self.logger.info("[%s] ReAct step %d/%d", self.name, step, max_steps)

            tools = get_schemas_for(self.allowed_tools)
            response = self.call_llm(self.memory.get_messages(), tools)
            if response is None:
                return "所有模型都无法响应，请稍后再试。"
            msg = response.choices[0].message

            if not msg.tool_calls:
                final_text = msg.content or ""
                # ---- 输出护栏 ----
                if self.enable_guard:
                    output_check = OutputGuard.scan(final_text)
                    if output_check.blocked:
                        return "[输出已被安全护栏拦截]"
                    final_text = output_check.sanitized
                self.memory.add_assistant_message(final_text)
                return final_text

            tool_calls_list = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
            self.memory.add_assistant_message(msg.content or "", tool_calls_list)

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    # LLM 偶尔会返回非法 JSON 参数——不能让整段对话崩掉，
                    # 记一条工具错误结果，让 LLM 自己纠错重来。
                    self.logger.warning(
                        "[%s] 工具 %s 参数解析失败，已跳过：%s",
                        self.name,
                        tc.function.name,
                        tc.function.arguments,
                    )
                    self.memory.add_tool_result(tc.id, f"工具参数解析失败：{tc.function.arguments}")
                    continue
                self.logger.info(
                    "[%s] 调用工具：%s(%s)", self.name, tc.function.name, tc.function.arguments
                )
                result = execute(tc.function.name, allowed_tools=self.allowed_tools, **args)
                self.memory.add_tool_result(tc.id, result)

        self.logger.warning("[%s] 达到最大步数 %d 仍未完成", self.name, max_steps)
        return "达到最大步数，暂时无法完成。请简化你的问题。"


# ====== 向后兼容：模块级 chat() 函数 ======
# server.py 和其他地方直接用 agent.chat("xxx") 的代码不受影响。
# 内部是一个默认的 Agent 实例，等价于重构前的全局 chat()。

_default_agent = Agent(name="default")


def chat(user_input: str) -> str:
    """模块级快捷函数——等价于使用默认 Agent 实例"""
    return _default_agent.chat(user_input)


# ====== 手动冒烟演示（不是自动化测试） ======
# 依赖真实 LLM（API key + 网络 + 花钱），输出非确定、无法断言——只做人工验证：
#   1. ReAct 循环能跑通、工具能真正被调用
#   2. 每次新建 Agent 实例保证记忆隔离（旧版共用 _default_agent 单例，
#      三个用例之间上下文互相污染、结果受顺序影响）
# 真正的自动化测试在 tests/ 目录。
if __name__ == "__main__":

    def smoke(name: str, prompt: str, expect_tool: str) -> None:
        agent = Agent(name=f"smoke-{name}")  # 独立记忆，互不干扰
        print(f"===== {name} =====")
        print(agent.chat(prompt))
        used = sorted(
            {
                tc["function"]["name"]
                for msg in agent.memory.messages
                if msg.get("role") == "assistant"
                for tc in msg.get("tool_calls", [])
            }
        )
        mark = "OK" if expect_tool in used else "MISS"
        print(f"[{mark}] 期望调用工具 {expect_tool}，实际调用：{used or '无'}")
        print("=" * 50 + "\n")

    smoke("计算", "12345 乘以 67890 等于多少", "calculate")
    smoke("搜索", "搜索 Python 最新版本", "web_search")
    smoke("代码执行", "请调用代码执行工具，用 Python 计算斐波那契数列前 20 项的和", "execute_code")
