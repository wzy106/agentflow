"""
Day 41：防骗流水线 —— 二手交易信息 → 多 Agent 协作 → 风险评估报告
===================================================================
用户发一条二手信息，流水线自动调度 3 个专家 Agent 并行工作：
  search Agent → 搜索商品市场行情
  analyze Agent → 对比价格是否异常
  audit Agent → 扫描诈骗话术
最后汇总输出一份风险评估报告。

这是 Day 36-40 所有模块的"总装线"：
  Orchestrator（调度） + compare_price（比价） + check_fraud_risk（诈骗检测）
"""

from logger import get_logger
from orchestrator import Orchestrator

logger = get_logger(__name__)

# 引导 LLM 拆解二手信息评估任务的 prompt 前缀
_CHECK_PROMPT_PREFIX = """请对以下二手交易信息进行全面的风险评估，分三步完成：

1. 搜索该商品在市场上的正常二手价格（参考闲鱼、转转等平台）
2. 对比卖家报价与市场价，判断价格是否异常
3. 扫描文字中的诈骗话术（如引导私下交易、先付款、陌生链接、保证金等）

二手信息：
"""


async def check_listing(text: str) -> str:
    """对一条二手交易信息进行全面的风险评估。

    流程：
      1. Orchestrator 拆解为 search + analyze + audit 三个子任务
      2. 三个 Agent 并行执行
      3. 汇总输出风险评估报告

    参数：
        text: 二手交易信息原文（含商品描述、价格、卖家话术等）

    返回：
        风险评估报告（含价格对比和诈骗检测结果）
    """
    if not text or not text.strip():
        return "错误：二手信息为空，无法评估"

    logger.info("防骗流水线启动，信息长度：%d 字符", len(text))

    orch = Orchestrator()
    user_input = _CHECK_PROMPT_PREFIX + text

    result = await orch.run(user_input, extra_context=text)
    logger.info("防骗流水线完成，报告长度：%d 字符", len(result))
    return result
