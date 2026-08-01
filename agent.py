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
    ):
        self.name = name
        self.logger = get_logger(f"agent.{name}")
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        self.memory = ConversationMemory(system_prompt=system_prompt or config.system_prompt)
        self.allowed_tools = allowed_tools
        self.temperature = temperature if temperature is not None else config.temperature
        self.max_tokens = max_tokens if max_tokens is not None else config.max_tokens
        self.enable_guard = enable_guard if enable_guard is not None else config.guard_enabled
        self.session_guard = SessionGuard() if self.enable_guard else None

    def call_llm(self, messages, tools=None):
        """调用 LLM——主模型失败时自动降级到备用模型"""
        models = [config.primary_model, config.backup_model]
        for model_name in models:
            try:
                kwargs = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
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


# ====== 测试 ======
if __name__ == "__main__":
    print("测试 1：计算")
    print(chat("12345 乘以 67890 等于多少"))
    print("\n" + "=" * 50 + "\n")

    print("测试 2：搜索")
    print(chat("搜索 Python 最新版本"))
    print("\n" + "=" * 50 + "\n")

    print("测试 3：代码执行")
    print(chat("写 Python 代码计算斐波那契数列前 20 项的和"))
