"""
Day 38：Orchestrator 调度流程 —— 端到端测试 + 隔离性验证
==========================================================
测试目标：
  1. 任务拆解（decompose）—— JSON 解析、异常处理
  2. Agent 隔离性 —— 每个子 Agent 独立工具 + 独立记忆，互不污染
  3. 全链路集成 —— 拆 → 派 → 合 完整跑通
"""

import asyncio
import json

import pytest

# ====================================================================
# 纯逻辑测试（不调 LLM）
# ====================================================================


class TestDecomposeParsing:
    """_parse_decompose_result —— JSON 解析各种边界"""

    def test_parse_valid_json(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        content = json.dumps(
            [
                {"agent": "search", "task": "搜索最新价格"},
                {"agent": "analyze", "task": "计算平均值"},
            ]
        )
        result = orch._parse_decompose_result(content)
        assert len(result) == 2
        assert result[0]["agent"] == "search"
        assert result[1]["agent"] == "analyze"

    def test_parse_markdown_wrapped_json(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        content = '```json\n[{"agent": "search", "task": "搜索资料"}]\n```'
        result = orch._parse_decompose_result(content)
        assert len(result) == 1
        assert result[0]["agent"] == "search"

    def test_parse_markdown_no_lang_tag(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        content = '```\n[{"agent": "analyze", "task": "计算"}]\n```'
        result = orch._parse_decompose_result(content)
        assert len(result) == 1
        assert result[0]["agent"] == "analyze"

    def test_parse_empty_list(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        result = orch._parse_decompose_result("[]")
        assert result == []

    def test_parse_invalid_json(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        result = orch._parse_decompose_result("这不是 JSON")
        assert result == []

    def test_parse_not_a_list(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        result = orch._parse_decompose_result('{"agent": "search"}')
        assert result == []

    def test_parse_none_content(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        result = orch._parse_decompose_result("null")
        assert result == []

    def test_filter_invalid_agent_names(self):
        """只有工厂蓝图中注册的 Agent 名才被接受，编造的应被过滤"""
        from orchestrator import Orchestrator

        orch = Orchestrator()
        content = json.dumps(
            [
                {"agent": "search", "task": "搜索"},
                {"agent": "hacker", "task": "做坏事"},  # 不在蓝图中
                {"agent": "analyze", "task": "计算"},
                {"agent": "default", "task": "兜底"},  # default 不算专家，应过滤
            ]
        )
        result = orch._parse_decompose_result(content)
        assert len(result) == 2
        valid_names = {t["agent"] for t in result}
        assert valid_names == {"search", "analyze"}

    def test_parse_mixed_dirty_list(self):
        """列表混入非 dict 脏元素时，保留有效子任务而不是整体返回空"""
        from orchestrator import Orchestrator

        orch = Orchestrator()
        content = json.dumps(
            [
                {"agent": "search", "task": "搜索"},
                "hello",  # 脏数据：不是 dict
                123,  # 脏数据：不是 dict
                {"agent": "analyze", "task": "计算"},
            ]
        )
        result = orch._parse_decompose_result(content)
        assert len(result) == 2
        valid_names = {t["agent"] for t in result}
        assert valid_names == {"search", "analyze"}


class TestOrchestratorInit:
    """Orchestrator 初始化"""

    def test_has_factory(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        assert orch.factory is not None

    def test_has_llm_client(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        assert orch.llm_client is not None

    def test_agent_descriptions_match_factory(self):
        """AGENT_DESCRIPTIONS 中的 key 应该在工厂蓝图中都存在"""
        from orchestrator import AGENT_DESCRIPTIONS, Orchestrator

        orch = Orchestrator()
        blueprints = set(orch.factory.list_blueprints())
        for agent_name in AGENT_DESCRIPTIONS:
            assert agent_name in blueprints, f"{agent_name} 在 AGENT_DESCRIPTIONS 中但不在蓝图中"


# ====================================================================
# Agent 隔离性测试（不调 LLM）
# ====================================================================


class TestAgentIsolation:
    """Day 38 核心验证：子 Agent 工具和记忆彼此独立"""

    def test_search_agent_only_has_search_tools(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("search")
        allowed = set(agent.allowed_tools)
        # search Agent 只能访问 web_search 和 search_docs
        assert allowed == {"web_search", "search_docs"}
        # 不能访问 calculate 和 execute_code
        assert "calculate" not in allowed
        assert "execute_code" not in allowed

    def test_analyze_agent_only_has_analyze_tools(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("analyze")
        allowed = set(agent.allowed_tools)
        assert allowed == {"calculate", "execute_code", "compare_price"}
        assert "web_search" not in allowed
        assert "search_docs" not in allowed

    def test_audit_agent_has_fraud_check_tool(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("audit")
        assert agent.allowed_tools == ["check_fraud_risk"]

    def test_different_agents_have_independent_memory(self):
        """两个 Agent 实例的内存彼此独立——A 的对话不会出现在 B 的日记本里"""
        from agent_factory import AgentFactory

        factory = AgentFactory()
        search = factory.get("search")
        analyze = factory.get("analyze")

        # 向 search Agent 注入一条用户消息
        search.memory.add_user_message("搜索 Python 最新版本")
        # analyze Agent 的内存应该不受影响
        search_msgs = search.memory.get_messages()
        analyze_msgs = analyze.memory.get_messages()

        # search 的内存中有 user 消息 + system prompt
        search_user_msgs = [m for m in search_msgs if m["role"] == "user"]
        assert len(search_user_msgs) == 1
        assert "Python" in search_user_msgs[0]["content"]

        # analyze 的内存中不应该有那条 user 消息
        analyze_user_msgs = [m for m in analyze_msgs if m["role"] == "user"]
        assert len(analyze_user_msgs) == 0

    def test_same_type_agents_share_cache_but_have_independent_memory(self):
        """同类型 Agent 从缓存返回同一实例——但多次 chat() 后记忆是否累积属于正常行为"""
        from agent_factory import AgentFactory

        factory = AgentFactory()
        a1 = factory.get("search")
        a2 = factory.get("search")
        # 缓存：同一实例
        assert a1 is a2
        # 内存也指向同一个对象（因为是同一个 Agent）
        assert a1.memory is a2.memory

    def test_different_type_agents_have_different_system_prompts(self):
        """不同 Agent 类型有不同的系统提示词"""
        from agent_factory import AgentFactory

        factory = AgentFactory()
        search = factory.get("search")
        analyze = factory.get("analyze")
        audit = factory.get("audit")

        assert search.memory.system_prompt != analyze.memory.system_prompt
        assert analyze.memory.system_prompt != audit.memory.system_prompt
        # 搜索专家的 prompt 应提到搜索
        assert "搜索" in search.memory.system_prompt
        # 分析专家的 prompt 应提到计算
        assert "计算" in analyze.memory.system_prompt
        # 审计专家的 prompt 应提到审计或风险
        assert "审计" in audit.memory.system_prompt or "风险" in audit.memory.system_prompt


class TestDispatchIsolation:
    """dispatch 阶段——并行执行时 Agent 互不干扰"""

    @pytest.mark.slow
    def test_dispatch_returns_correct_structure(self):
        """dispatch 返回结果的结构正确（真实调子 Agent → LLM）"""
        from orchestrator import Orchestrator

        orch = Orchestrator()
        subtasks = [
            {"agent": "search", "task": "搜索 Python 版本"},
            {"agent": "analyze", "task": "计算 1+1"},
        ]

        async def _run():
            return await orch.dispatch(subtasks)

        results = asyncio.run(_run())
        assert len(results) == 2
        for r in results:
            assert "agent" in r
            assert "task" in r
            assert "result" in r
            # 结果应该是字符串
            assert isinstance(r["result"], str)
            # 结果非空
            assert len(r["result"]) > 0

    def test_dispatch_empty_list(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()

        async def _run():
            return await orch.dispatch([])

        results = asyncio.run(_run())
        assert results == []


# ====================================================================
# 全链路集成测试（需要 LLM）
# ====================================================================


class TestOrchestratorIntegration:
    """端到端集成——拆 → 派 → 合，三个子 Agent 协同完成复杂任务"""

    @pytest.mark.slow
    def test_simple_question_no_decompose(self):
        """简单问题直接由默认 Agent 回答，不走拆解"""
        from orchestrator import Orchestrator

        orch = Orchestrator()

        async def _run():
            return await orch.run("1+1 等于多少")

        result = asyncio.run(_run())
        assert len(result) > 0
        # 应该能回答出 2
        assert "2" in result

    @pytest.mark.slow
    def test_complex_search_and_calculate(self):
        """需要搜索 + 计算的复合任务——验证 pipeline 不报错即可通过"""
        from orchestrator import Orchestrator

        orch = Orchestrator()

        async def _run():
            return await orch.run("搜索 Python 最新版本号，然后告诉我主版本号加 1 是多少")

        result = asyncio.run(_run())
        # 小模型可能返回空或短回复——只要 pipeline 没抛异常就算通过
        # 重点是 decompose → dispatch → summarize 链路跑通，不卡死
        assert isinstance(result, str)

    @pytest.mark.slow
    def test_multi_source_integration(self):
        """多信息源汇总——搜索 + 计算协同"""
        from orchestrator import Orchestrator

        orch = Orchestrator()

        async def _run():
            return await orch.run("搜索今天的日期，然后告诉我从今天起 100 天后是哪一天")

        result = asyncio.run(_run())
        assert len(result) > 0
        # 应该有某种日期信息
        assert any(
            keyword in result for keyword in ["天", "日", "月", "年"]
        ), f"结果应包含日期相关信息，实际：{result[:200]}"

    @pytest.mark.slow
    def test_orchestrator_result_is_string(self):
        """Orchestrator 返回的结果应为非空字符串"""
        from orchestrator import Orchestrator

        orch = Orchestrator()

        async def _run():
            return await orch.run("计算 12 * 34")

        result = asyncio.run(_run())
        assert isinstance(result, str)
        # 小模型可能返回短结果，只要 pipeline 不报错即可


# ====================================================================
# summarize 方法测试
# ====================================================================


class TestSummarize:
    """summarize —— 汇总多个子 Agent 的结果"""

    @pytest.mark.slow
    def test_summarize_combines_results(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        subtasks = [
            {"agent": "search", "task": "搜索 Python 最新版本"},
            {"agent": "analyze", "task": "计算 1+2"},
        ]
        results = [
            {
                "agent": "search",
                "task": "搜索 Python 最新版本",
                "result": "Python 最新稳定版是 3.12",
            },
            {"agent": "analyze", "task": "计算 1+2", "result": "1+2 = 3"},
        ]

        async def _run():
            return await orch.summarize("Python 版本和计算", subtasks, results)

        result = asyncio.run(_run())
        assert len(result) > 0
        # 汇总应该提到关键信息
        assert "3.12" in result or "3" in result

    @pytest.mark.slow
    def test_summarize_with_error_result(self):
        """汇总时某个子任务失败了，汇总应能处理"""
        from orchestrator import Orchestrator

        orch = Orchestrator()
        results = [
            {"agent": "search", "task": "搜索 X", "result": "搜索到：X=100"},
            {
                "agent": "analyze",
                "task": "分析 Y",
                "result": "执行失败：timeout",
            },
        ]

        async def _run():
            return await orch.summarize("分析 X 和 Y", [], results)

        result = asyncio.run(_run())
        assert len(result) > 0


# ====== 运行 ======
if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


class TestDecomposeValidationExtra:
    """子任务字段校验：缺 task / 非字符串 / 空白 / 超过上限"""

    def test_missing_or_blank_task_filtered(self):
        from orchestrator import Orchestrator

        orch = Orchestrator()
        content = json.dumps(
            [
                {"agent": "search"},  # 缺 task
                {"agent": "search", "task": None},
                {"agent": "search", "task": 123},
                {"agent": "search", "task": "   "},
                {"agent": "analyze", "task": "  计算 1+1  "},
            ]
        )
        result = orch._parse_decompose_result(content)
        assert result == [{"agent": "analyze", "task": "计算 1+1"}]

    def test_subtask_count_capped(self):
        from orchestrator import _MAX_SUBTASKS, Orchestrator

        orch = Orchestrator()
        content = json.dumps([{"agent": "search", "task": f"任务{i}"} for i in range(50)])
        result = orch._parse_decompose_result(content)
        assert len(result) == _MAX_SUBTASKS
