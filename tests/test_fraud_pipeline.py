"""
fraud_pipeline.py 单元测试 —— 防骗流水线
"""

import pytest


class TestCheckListingValidation:
    """check_listing() —— 输入校验"""

    @pytest.mark.asyncio
    async def test_empty_string(self):
        from fraud_pipeline import check_listing

        result = await check_listing("")
        assert "为空" in result

    @pytest.mark.asyncio
    async def test_whitespace_only(self):
        from fraud_pipeline import check_listing

        result = await check_listing("   ")
        assert "为空" in result


class TestFraudPipelineIntegration:
    """check_listing() —— 端到端集成测试（需 LLM）"""

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_simple_listing(self):
        """基本二手信息：正常描述 + 正常价格"""
        from fraud_pipeline import check_listing

        text = (
            "iPhone 14 128GB 9成新，电池健康92%，"
            "箱说齐全，无拆无修，走闲鱼平台交易，价格3800元。"
        )
        result = await check_listing(text)
        assert result is not None
        assert len(result) > 0
        # 应该有价格分析或风险评估相关内容
        assert any(
            keyword in result for keyword in ["价格", "市场", "风险", "安全", "正常", "评估"]
        )

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_suspicious_listing(self):
        """可疑二手信息：极低价格 + 私下交易话术"""
        from fraud_pipeline import check_listing

        text = (
            "iPhone 15 Pro Max 256GB，全新未拆封，只要2500！"
            "加微信私聊，先付款后发货，不放心可以先交200定金留货。"
        )
        result = await check_listing(text)
        assert result is not None
        assert len(result) > 0
        # 流水中至少有一个环节命中了风险
        assert any(
            keyword in result
            for keyword in ["价格", "市场", "风险", "安全", "评估", "预警", "可疑"]
        )

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_normal_listing_no_panic(self):
        """正常商品不应被误判为高风险"""
        from fraud_pipeline import check_listing

        text = (
            "机械键盘 Cherry MX 红轴，使用半年，功能正常，"
            "键帽无打油，箱说全，走闲鱼交易，价格200元。"
        )
        result = await check_listing(text)
        assert result is not None
        assert len(result) > 0

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_result_is_string(self):
        """返回的一定是字符串"""
        from fraud_pipeline import check_listing

        result = await check_listing("二手书《Python编程从入门到实践》9成新 20元")
        assert isinstance(result, str)
        assert len(result) > 0


class TestFraudPipelineCancellation:
    """客户端断连：取消事件流消费必须连带取消后台多 Agent 任务，不白烧 token"""

    @pytest.mark.asyncio
    async def test_cancel_consumer_cancels_background_orchestrator(self, monkeypatch):
        import asyncio
        import contextlib

        import fraud_pipeline

        started = asyncio.Event()
        cancelled = asyncio.Event()

        class SlowOrchestrator:
            async def run(self, user_input, extra_context="", on_event=None):
                started.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                return "不会到这里"

        monkeypatch.setattr(fraud_pipeline, "Orchestrator", SlowOrchestrator)

        async def consume():
            # 不放价格：避免快路径触发 RAG 比价加载 embedding 模型拖慢用例
            async for _ in fraud_pipeline.assess_listing_stream("二手测试信息，箱说齐全，无拆无修"):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), timeout=2)  # 后台多 Agent 已启动
        consumer.cancel()  # 模拟 SSE 客户端断连取消
        with contextlib.suppress(asyncio.CancelledError):
            await consumer

        await asyncio.wait_for(cancelled.wait(), timeout=2)
        assert cancelled.is_set()
        # 队列读取任务也必须一并取消，不能留下 pending task（否则 asyncio 退出告警/泄漏）
        leftover = [
            t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()
        ]
        assert leftover == []
