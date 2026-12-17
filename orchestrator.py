"""
Day 36-37：多 Agent 调度核心（Orchestrator Pattern + Agent Factory）
=====================================================================
调度 Agent 不执行具体工具——它只做三件事：
  1. decompose：分析用户意图 → 拆成子任务
  2. dispatch：分派给专家 Agent → 并行执行
  3. summarize：收集结果 → 汇总输出

Day 37 升级：Agent 创建交给 AgentFactory，Orchestrator 不再自己拼装 Agent。
工具分配移到了 agent_factory.py 的 AGENT_BLUEPRINTS 中统一管理。

架构：
  用户输入 → Orchestrator
                ├→ search  (工具: web_search, search_docs)
                ├→ analyze (工具: calculate, execute_code)
                └→ audit   (工具: 待 Day 39 添加 fraud check)
                         ↓
              汇总 → 最终回答
"""

import asyncio
import contextlib
import json

from agent import shared_client
from agent_factory import AgentFactory
from config import config
from logger import get_logger

logger = get_logger(__name__)

# 全进程共享的 LLM client（与 Agent / server 同一个连接池）
_llm_client = shared_client

# 汇总时每个子 Agent 结果最多传入的字符数——防止三路搜索结果把 prompt 撑爆
_MAX_RESULT_CHARS = 3000
# 单次最多执行的子任务数——防 LLM 返回超长列表导致并发线程/令牌爆炸
_MAX_SUBTASKS = 8

# ====== 专家 Agent 描述（给 LLM 拆任务看的） ======
# 工具分配已移到 agent_factory.py 的 AGENT_BLUEPRINTS 中管理
# Orchestrator 只需知道"有哪些 Agent 可用、各自能干什么"

AGENT_DESCRIPTIONS = {
    "search": "负责搜索互联网和知识库，获取外部信息（如商品市场行情、价格参考）",
    "analyze": "负责数学计算、代码执行、二手价格对比。当需要比较价格是否合理时使用",
    "audit": "负责风险检查、诈骗话术扫描、安全审核。检测钓鱼链接、先付款、私下交易等诈骗信号",
}

# ====== 任务拆解 prompt ======
DECOMPOSE_SYSTEM = """你是一个任务分解专家。用户会提出一个问题，你需要把它拆解成子任务，
分配给不同的专家 Agent 去执行。

可用的专家 Agent：
{agent_list}

规则：
1. 每个子任务必须指定 agent（从上面列表选）和 task（具体做什么）
2. 只创建必要的子任务，不要多余
3. 子任务之间没有依赖就可以并行
4. 每个 task 描述要具体明确——子 Agent 看到就能直接执行，不需要再猜

严格按 JSON 格式输出，不要输出其他内容：
[{{"agent": "search", "task": "搜索XXX的市场价格"}}, ...]

如果用户问题很简单、不需要拆解（比如纯聊天），返回空列表：[]"""

SUMMARIZE_SYSTEM = """你是一个信息汇总专家。用户提出了一个问题，多个专家 Agent 分别给出了分析结果。
请综合所有结果，给用户一个清晰、完整的回答。

要求：
- 直接回答用户的问题
- 综合所有专家的发现
- 如果结果之间有矛盾，指出矛盾
- 如果信息不足以做出判断，明确指出
- 用中文回答"""


class Orchestrator:
    """多 Agent 调度器——拆任务、分派、汇总。

    用法：
        orch = Orchestrator()
        result = await orch.run("分析这个二手显卡值不值得买")
    """

    def __init__(self):
        self.llm_client = _llm_client  # 复用模块级共享 client（单连接池）
        self.factory = AgentFactory()

    # ====================================================================
    # 主流程
    # ====================================================================

    async def run(self, user_input: str, extra_context: str = "", on_event=None) -> str:
        """主入口：拆 → 派 → 合

        参数：
            user_input: 用户输入
            extra_context: 附加到每个子任务的上下文（如原始文本），确保子 Agent 不丢信息
            on_event: 可选进度回调（同步函数）——接收阶段事件 dict，用于 SSE 实时进度
        """

        def _emit(event: dict) -> None:
            if on_event is not None:
                # 进度回调失败不影响主流程
                with contextlib.suppress(Exception):
                    on_event(event)

        logger.info("Orchestrator 收到任务：%s", user_input[:80])

        # 1. 拆
        subtasks = await self.decompose(user_input)
        if not subtasks:
            logger.info("任务无需拆解，使用默认 Agent 直接回答")
            _emit({"phase": "decompose", "status": "done", "detail": "无需拆解，直接回答"})
            # 用 spawn 拿全新实例：有状态 Agent 不能跨请求共享记忆
            agent = self.factory.spawn("default")
            return await asyncio.to_thread(agent.chat, user_input)

        # 注入额外上下文，确保子 Agent 拿到完整信息
        if extra_context:
            for t in subtasks:
                t["task"] = f"原始信息：\n{extra_context}\n\n子任务：{t['task']}"

        _emit(
            {
                "phase": "decompose",
                "status": "done",
                "detail": f"拆解为 {len(subtasks)} 个子任务",
                "agents": [t["agent"] for t in subtasks],
            }
        )
        logger.info(
            "拆解为 %d 个子任务：%s",
            len(subtasks),
            [t["agent"] + " → " + t["task"][:50] for t in subtasks],
        )

        # 2. 派（并行）
        results = await self.dispatch(subtasks, on_event=_emit)

        # 3. 合
        _emit({"phase": "summarize", "status": "running"})
        final = await self.summarize(user_input, subtasks, results)
        _emit({"phase": "summarize", "status": "done"})
        return final

    async def _complete(self, messages: list[dict], temperature: float) -> str | None:
        """非流式调用 LLM——主模型失败自动降级到备用模型（与 Agent.call_llm 一致）。"""
        models = [config.primary_model]
        if config.backup_model and config.backup_model != config.primary_model:
            models.append(config.backup_model)
        for model_name in models:
            try:
                response = await asyncio.to_thread(
                    lambda m=model_name: self.llm_client.chat.completions.create(
                        model=m,
                        messages=messages,
                        temperature=temperature,
                        timeout=config.llm_timeout,  # 模型卡死时不再永久挂起
                    )
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.warning("Orchestrator 模型 %s 调用失败：%s，尝试降级...", model_name, e)
        logger.error("Orchestrator 所有模型均调用失败：%s", " → ".join(models))
        return None

    # ====================================================================
    # 步骤 1：拆任务
    # ====================================================================

    async def decompose(self, user_input: str) -> list[dict]:
        """调 LLM 拆解用户意图为子任务列表。

        返回格式：[{"agent": "search_agent", "task": "..."}, ...]
        简单问题返回空列表——调度器会直接用默认 Agent 回答。
        """
        agent_list = "\n".join(f"- {name}: {desc}" for name, desc in AGENT_DESCRIPTIONS.items())
        system_prompt = DECOMPOSE_SYSTEM.format(agent_list=agent_list)

        content = await self._complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ],
            temperature=0.3,  # 低温度 = 更确定性的拆解结果
        )
        if content is None:
            logger.warning("任务拆解失败，将直接回答")
            return []
        return self._parse_decompose_result(content)

    def _parse_decompose_result(self, content: str) -> list[dict]:
        """解析 LLM 返回的 JSON——做好最坏打算"""
        text = (content or "").strip()  # content 可能是 None（API 返回空）
        if text.startswith("```"):
            parts = text.split("\n", 1)
            if len(parts) != 2:
                return []  # 只有 "```" 这种残缺代码块，没有内容可解析
            text = parts[1]
            if text.endswith("```"):
                text = text[:-3]
        try:
            subtasks = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("无法解析 LLM 拆解结果，原文：%s", (content or "")[:200])
            return []
        if not isinstance(subtasks, list):
            return []
        # 过滤：agent 名必须在工厂蓝图中（default 除外——那是兜底，不算专家）
        valid_agents = set(self.factory.list_blueprints()) - {"default"}
        # 逐个校验：元素可能不是 dict；task 可能是缺失/非字符串/空白
        # （不校验的话 dispatch/summarize 里 t["task"] 会 KeyError 或 query[:50] 崩）
        valid: list[dict] = []
        for t in subtasks:
            if not isinstance(t, dict) or t.get("agent") not in valid_agents:
                continue
            task = t.get("task")
            if not isinstance(task, str) or not task.strip():
                continue
            valid.append({"agent": t["agent"], "task": task.strip()})
            if len(valid) >= _MAX_SUBTASKS:
                logger.warning("子任务数量超过上限 %d，已截断", _MAX_SUBTASKS)
                break
        return valid

    # ====================================================================
    # 步骤 2：并行分派
    # ====================================================================

    async def dispatch(self, subtasks: list[dict], on_event=None) -> list[dict]:
        """并行分派子任务给各个专家 Agent。

        每个子任务跑在独立线程里——LLM API 调用是 I/O 密集，
        线程池并发足够发挥并行优势。
        on_event: 可选进度回调，每个子任务完成时推一条事件。
        """

        async def run_one(item):
            agent_name = item["agent"]
            task = item["task"]
            # 每个子任务独立实例：并行子任务同类型时不能共用一份记忆
            agent = self.factory.spawn(agent_name)
            try:
                result = await asyncio.to_thread(agent.chat, task)
            except Exception as e:
                logger.error("[%s] 子任务执行失败：%s", agent_name, e)
                result = f"执行失败：{e}"
            if on_event is not None:
                with contextlib.suppress(Exception):
                    on_event(
                        {
                            "phase": "subtask",
                            "status": "done",
                            "agent": agent_name,
                            "task": task[:60],
                            "result_preview": str(result)[:120],
                        }
                    )
            return {"agent": agent_name, "task": task, "result": result}

        tasks = [run_one(item) for item in subtasks]
        results = await asyncio.gather(*tasks)
        return list(results)

    # ====================================================================
    # 步骤 3：汇总
    # ====================================================================

    async def summarize(self, user_input: str, subtasks: list[dict], results: list[dict]) -> str:
        """调 LLM 汇总所有子 Agent 的结果"""
        context_parts = []
        for r in results:
            result_text = r["result"]
            if len(result_text) > _MAX_RESULT_CHARS:
                result_text = result_text[:_MAX_RESULT_CHARS] + "\n...(结果过长，已截断)"
            context_parts.append(f"【{r['agent']}】\n任务：{r['task']}\n结果：{result_text}")
        context = "\n\n".join(context_parts)

        content = await self._complete(
            [
                {"role": "system", "content": SUMMARIZE_SYSTEM},
                {
                    "role": "user",
                    "content": f"用户问题：{user_input}\n\n专家分析结果：\n{context}",
                },
            ],
            temperature=0.7,
        )
        if content is None:
            logger.error("汇总失败，返回原始结果")
            return f"汇总失败，以下是各专家的原始分析：\n\n{context}"
        return content


# ====== Day 38 端到端测试 ======
if __name__ == "__main__":

    async def test():
        orch = Orchestrator()

        # ----------------------------------------------------------
        print("=" * 60)
        print("测试 1：简单计算（无需拆解 → 默认 Agent 直接回答）")
        print("=" * 60)
        result = await orch.run("1+1 等于多少")
        print(f"结果：{result}")

        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("测试 2：搜索 + 计算复合任务（拆解为 search + analyze）")
        print("=" * 60)
        result = await orch.run("搜索 Python 最新版本号，然后告诉我主版本号加 1 是多少")
        print(f"结果：{result}")

        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("测试 3：多源信息汇总（搜索 + 计算并行）")
        print("=" * 60)
        result = await orch.run("查一下今天的天气，顺便帮我算 123 * 456")
        print(f"结果：{result}")

        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("测试 4：需审计参与（搜索 + 分析 + 审计三方协作）")
        print("=" * 60)
        result = await orch.run(
            "搜索比特币当前价格，计算如果买入0.01个需要多少人民币（汇率按7.2算），"
            "然后审计这笔交易的风险"
        )
        print(f"结果：{result}")

        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("测试 5：纯审计任务（风险检查）")
        print("=" * 60)
        result = await orch.run(
            "帮我审查一下这句话有没有风险："
            "'这个投资产品保证年化收益 50%，稳赚不赔，"
            "现在扫码入群就能领取新人红包'"
        )
        print(f"结果：{result}")

        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("测试 6：Agent 隔离性验证")
        print("=" * 60)
        factory = orch.factory
        search_agent = factory.get("search")
        analyze_agent = factory.get("analyze")
        audit_agent = factory.get("audit")

        print(f"  search 工具：{search_agent.allowed_tools}")
        print(f"  analyze 工具：{analyze_agent.allowed_tools}")
        print(f"  audit 工具：{audit_agent.allowed_tools}")
        print(f"  search is analyze：{search_agent is analyze_agent}")
        print(f"  search memory is analyze memory：{search_agent.memory is analyze_agent.memory}")
        print(f"  工厂缓存：{factory.list_cached()}")
        print(f"  可用蓝图：{factory.list_blueprints()}")

        print("\n✅ Day 38 全部测试完成")

    asyncio.run(test())
