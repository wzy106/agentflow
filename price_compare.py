"""
Day 40：二手比价工具 —— RAG 市场均价 + 偏离预警
====================================================
从 RAG 知识库检索同类商品市场均价，对比用户给出的二手价格，
偏离超过 30% 自动预警。
"""

import math
import re

from logger import get_logger
from rag import rag

logger = get_logger(__name__)

# 从 RAG 结果中提取市场均价范围的模式
# 容忍：无冒号、分隔符用 - / ~ / 至 / 到、带小数
_PRICE_PATTERN = re.compile(
    r"(?:市场)?均价\s*[：:]?\s*(\d+(?:\.\d+)?)\s*[-~至到]\s*(\d+(?:\.\d+)?)\s*元"
)

# 偏离阈值
_WARN_THRESHOLD = 0.30  # 30%


def _extract_market_price(rag_results: list[str]) -> tuple[float, float] | None:
    """从 RAG 检索结果中提取第一条有效市场均价，返回 (low, high)。"""
    for result in rag_results:
        m = _PRICE_PATTERN.search(result)
        if m:
            low, high = float(m.group(1)), float(m.group(2))
            # 脏数据保护：0/负数会导致后面除零，区间倒置则偏离计算方向错误
            if low <= 0 or high <= 0 or low > high:
                continue
            logger.debug("提取到市场均价：%.0f ~ %.0f 元", low, high)
            return low, high
    return None


def compare_price(item: str, price: float) -> str:
    """对比二手价格与市场均价，偏离超过 30% 自动预警。

    参数：
        item:  商品描述，如 "iPhone 14 128GB 二手 9成新"
        price: 卖家报价（元），如 2500.0

    返回：
        比价报告，含市场参考价、偏离幅度、预警信息
    """
    if not isinstance(item, str) or not item.strip():
        return "错误：商品描述为空"
    try:
        price = float(price)
    except (TypeError, ValueError):
        return "错误：价格必须是数字"
    if not math.isfinite(price) or price <= 0:
        return "错误：价格必须大于 0"

    # 第 1 步：RAG 检索同类商品
    results = rag.retrieve(item, top_k=3)

    if not results:
        return (
            f"未在知识库中找到「{item}」的市场参考价，无法比价。建议先上传相关商品的市场价格数据。"
        )

    # 第 2 步：提取市场均价区间
    market_range = _extract_market_price(results)
    if market_range is None:
        return (
            f"知识库中找到了「{item}」相关内容，但未解析到市场均价信息。\n"
            f"RAG 返回内容摘要：{results[0][:200]}..."
        )

    market_low, market_high = market_range
    market_mid = (market_low + market_high) / 2

    # 第 3 步：计算偏离幅度
    if price < market_low:
        deviation = (market_low - price) / market_low
        direction = "低于"
    elif price > market_high:
        deviation = (price - market_high) / market_high
        direction = "高于"
    else:
        # 在市场价区间内 → 正常
        return (
            f"【比价报告】{item}\n"
            f"卖家报价：{price:.0f} 元\n"
            f"市场均价：{market_low:.0f} ~ {market_high:.0f} 元\n"
            f"结论：价格在市场正常范围内，未发现异常。"
        )

    deviation_pct = deviation * 100

    # 第 4 步：判断是否超过 30% 预警线
    if deviation_pct <= _WARN_THRESHOLD * 100:
        level = "轻微偏离"
        advice = "价格基本正常，可以接受。"
    elif direction == "高于":
        level = "高价预警"
        advice = (
            f"卖家报价比市场均价高出 {deviation_pct:.0f}%，远超 30% 预警线。"
            f"建议砍价到 {market_low:.0f} ~ {market_high:.0f} 元区间，或换一个卖家。"
        )
    else:
        level = "低价可疑"
        advice = (
            f"卖家报价比市场均价低 {deviation_pct:.0f}%，远超 30% 预警线。"
            f"价格异常偏低可能是诈骗（先付款后拉黑）、残次品、或赃物。"
            f"建议：要求当面验货交易，不付定金，不点陌生链接。"
        )

    logger.info(
        "比价：%s 报价 %.0f，市场 %.0f~%.0f，偏离 %.0f%%，结论：%s",
        item,
        price,
        market_low,
        market_high,
        deviation_pct,
        level,
    )

    return (
        f"【比价报告】{item}\n"
        f"卖家报价：{price:.0f} 元\n"
        f"市场均价：{market_low:.0f} ~ {market_high:.0f} 元（中位数 {market_mid:.0f} 元）\n"
        f"偏离幅度：{direction}市场 {deviation_pct:.0f}%\n"
        f"结论：【{level}】{advice}"
    )
