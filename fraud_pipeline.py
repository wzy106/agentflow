"""
Day 41 + 2026-12 产品升级：防骗流水线 —— 规则快路径 + 多 Agent 协作 + 结构化结果
==================================================================================
二手交易信息 → 风险评估报告，分成两条路：

  1. 确定性快路径（不依赖 LLM/网络）
     本地规则引擎（12 条诈骗规则）+ 报价提取 + RAG 市场比价。
     LLM 挂了也能立刻给出基础结论 —— "规则信号是确定性的，LLM 只负责补充解释"。

  2. 多 Agent 协作（search + analyze + audit 并行 → summarize）
     在快路径结论之上补充语义级分析，逐阶段产出进度事件。

对外接口：
  assess_listing_fast(text) -> dict      纯本地规则快评估
  assess_listing_stream(text)            异步生成器：阶段事件 + final（含结构化 data）
  assess_listing(text) -> dict           收集最终结构化结果
  check_listing(text) -> str             兼容旧接口：返回文本报告
"""

import asyncio
import contextlib
import re

from fraud_rules import collect_hits
from logger import get_logger
from orchestrator import Orchestrator
from price_compare import compare_price

logger = get_logger(__name__)

# 引导 LLM 拆解二手信息评估任务的 prompt 前缀
_CHECK_PROMPT_PREFIX = """请对以下二手交易信息进行全面的风险评估，分三步完成：

1. 搜索该商品在市场上的正常二手价格（参考闲鱼、转转等平台）
2. 对比卖家报价与市场价，判断价格是否异常
3. 扫描文字中的诈骗话术（如引导私下交易、先付款、陌生链接、保证金等）

二手信息：
"""

# ====================================================================
# 确定性快路径：规则 + 报价提取 + 比价（不调用 LLM）
# ====================================================================

# 从二手信息里提取卖家报价：支持 "价格3800元" / "价格：3800" / "¥3800" / "3800块"
_PRICE_RE = re.compile(
    r"(?:¥|￥|价格|报价|要价|售价)\s*[:：]?\s*(\d+(?:\.\d+)?)"
    r"|(\d+(?:\.\d+)?)\s*(?:元|块|RMB|rmb)"
)

_ALERT_LABELS = {"high": "高危", "medium": "中危", "low": "低危", "none": "未见明显风险"}
_ALERT_ADVICE = {
    "high": "存在明确诈骗话术，强烈建议停止交易，或只走平台担保流程。",
    "medium": "有可疑信号，建议核实卖家信用并要求平台内交易。",
    "low": "有轻微提示项，保持警惕，走平台正规流程。",
    "none": "规则库未命中已知诈骗模式，但仍建议走平台担保交易。",
}
_RISK_LABELS = {"high": "高危", "medium": "中危", "low": "低危"}


def extract_price(text: str) -> float | None:
    """从文本中提取报价（元）。没找到返回 None。"""
    m = _PRICE_RE.search(text or "")
    if not m:
        return None
    try:
        return float(m.group(1) or m.group(2))
    except (TypeError, ValueError):
        return None


def assess_listing_fast(text: str, with_price: bool = True) -> dict:
    """确定性快路径评估——纯本地规则 + 可选 RAG 比价，不调用 LLM。

    with_price=False 时跳过 RAG 比价（规则快路径评测用：不加载 embedding 模型/知识库）。
    返回结构化结果，字段：
      alert_level / alert_label / hits / quoted_price / price_report / advice / summary
    """
    hits = collect_hits(text)
    high = sum(1 for h in hits if h["risk"] == "high")
    medium = sum(1 for h in hits if h["risk"] == "medium")
    if high >= 1:
        alert_level = "high"
    elif medium >= 1:
        alert_level = "medium"
    elif hits:
        alert_level = "low"
    else:
        alert_level = "none"

    quoted_price = extract_price(text)
    price_report = ""
    if quoted_price is not None and with_price:
        try:
            price_report = compare_price(text, quoted_price)
        except Exception as e:
            # RAG/模型异常绝不能拖垮规则快路径
            logger.warning("快路径比价失败（已跳过比价）：%s", e)
            price_report = f"价格对比暂不可用：{e}"

    summary = f"命中 {len(hits)} 条规则信号，综合风险等级：{_ALERT_LABELS[alert_level]}"
    return {
        "alert_level": alert_level,
        "alert_label": _ALERT_LABELS[alert_level],
        "hits": hits,
        "quoted_price": quoted_price,
        "price_report": price_report,
        "advice": _ALERT_ADVICE[alert_level],
        "summary": summary,
    }


def render_fast_report(fast: dict) -> str:
    """把快路径结构化结果渲染成文本（给 check_listing / 终端/日志用）"""
    lines = [f"【规则快路径】{fast['summary']}"]
    for i, h in enumerate(fast["hits"], 1):
        label = _RISK_LABELS.get(h["risk"], h["risk"])
        lines.append(f"{i}. [{label}] {h['rule']}：{h['reason']}")
    if fast.get("price_report"):
        lines.append("")
        lines.append(fast["price_report"])
    lines.append("")
    lines.append(f"初步建议：{fast['advice']}")
    return "\n".join(lines)


def _build_result(fast: dict, llm_report: str | None, degraded: bool) -> dict:
    """合并快路径 + LLM 深度分析，产出（文本报告, 结构化数据）"""
    fast_text = render_fast_report(fast)
    if degraded or not llm_report:
        llm_section = (
            "【多 Agent 深度分析】LLM 暂不可用，以上为规则引擎与比价的确定性结论"
            "（已降级，仅供参考）。"
        )
    else:
        llm_section = f"【多 Agent 深度分析】\n{llm_report}"

    data = {
        "alert_level": fast["alert_level"],
        "alert_label": fast["alert_label"],
        "hits": fast["hits"],
        "quoted_price": fast["quoted_price"],
        "price_report": fast["price_report"],
        "advice": fast["advice"],
        "summary": fast["summary"],
        "degraded": degraded,
        "llm_report": llm_report or "",
    }
    return {"text": f"{fast_text}\n\n{llm_section}", "data": data}


async def assess_listing_stream(text: str):
    """防骗评估事件流（异步生成器）。

    产出：
      {"type": "phase", "phase": ..., "status": ...}   各阶段进度（前端实时展示）
      {"type": "final", "content": 完整文本报告, "data": 结构化结果}

    LLM / 多 Agent 阶段任何异常都不影响最终产出——自动降级为规则快路径结果。
    """
    # ---- 阶段 1：确定性规则快路径 ----
    yield {"type": "phase", "phase": "rule_scan", "status": "running"}
    fast = await asyncio.to_thread(assess_listing_fast, text)
    yield {
        "type": "phase",
        "phase": "rule_scan",
        "status": "done",
        "data": {
            "alert_level": fast["alert_level"],
            "alert_label": fast["alert_label"],
            "hit_count": len(fast["hits"]),
            "quoted_price": fast["quoted_price"],
        },
    }

    # ---- 阶段 2：多 Agent 协作（逐子任务进度通过队列转发）----
    yield {"type": "phase", "phase": "multi_agent", "status": "running"}

    queue: asyncio.Queue = asyncio.Queue()

    def _emit(event: dict) -> None:
        queue.put_nowait(event)

    orch = Orchestrator()
    run_task = asyncio.create_task(
        orch.run(_CHECK_PROMPT_PREFIX + text, extra_context=text, on_event=_emit)
    )
    pending_getter: asyncio.Task | None = None

    try:
        while True:
            pending_getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait(
                {run_task, pending_getter}, return_when=asyncio.FIRST_COMPLETED
            )
            if pending_getter in done:
                event = pending_getter.result()
                pending_getter = None
            else:
                pending_getter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending_getter
                pending_getter = None
                event = None
            if event is not None:
                if "type" not in event:
                    event = {"type": "phase", **event}
                yield event
            if run_task.done():
                # 把队列里剩余的进度事件全部转发出去
                while not queue.empty():
                    event = queue.get_nowait()
                    if "type" not in event:
                        event = {"type": "phase", **event}
                    yield event
                break
    finally:
        # 客户端断连 / 生成器被提前关闭：取消还在跑的多 Agent 任务与等待中的
        # 队列读取任务，别白烧 token，也别留下 pending task 泄漏。
        # （SSE 心跳层取消的是本生成器，子任务必须在这里显式收尾）
        if pending_getter is not None and not pending_getter.done():
            pending_getter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pending_getter
        if not run_task.done():
            run_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await run_task

    degraded = False
    try:
        llm_report = run_task.result()
    except Exception as e:
        logger.error("防骗流水线多 Agent 阶段失败，降级为规则快路径：%s", e)
        llm_report = None
        degraded = True

    result = _build_result(fast, llm_report, degraded)
    yield {"type": "final", "content": result["text"], "data": result["data"]}


async def assess_listing(text: str) -> dict:
    """评估一条二手信息，返回最终结构化结果（data 字段）。"""
    final_data: dict = {}
    async for event in assess_listing_stream(text):
        if event["type"] == "final":
            final_data = event["data"]
    return final_data


async def check_listing(text: str) -> str:
    """对一条二手交易信息进行全面的风险评估（兼容旧接口，返回文本报告）。

    流程：
      1. 规则快路径：本地 12 条规则 + 报价提取 + RAG 比价（确定性、不等 LLM）
      2. Orchestrator 拆解为 search + analyze + audit 三个子任务并行执行
      3. 汇总输出风险评估报告；LLM 失败时自动降级为快路径结论
    """
    if not text or not text.strip():
        return "错误：二手信息为空，无法评估"

    logger.info("防骗流水线启动，信息长度：%d 字符", len(text))

    result = ""
    async for event in assess_listing_stream(text):
        if event["type"] == "final":
            result = event["content"]

    logger.info("防骗流水线完成，报告长度：%d 字符", len(result))
    return result
