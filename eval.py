"""
Day 45：Agent 自动化评测脚本
=============================
遍历 eval_dataset.py 的 110 条测试用例 → 跑 Agent → 统计指标 → 生成报告

指标：
  - 工具调用准确率（是否调了正确的工具）
  - 关键词命中率（输出是否包含期望关键词）
  - 分类得分（每类独立统计）
  - 平均响应时间
  - 漏报率 / 误报率（欺诈检测专用）

用法：
  python eval.py              # 跑全部 110 条
  python eval.py --quick       # 快速模式：每类只跑 5 条
  python eval.py --category fraud  # 只跑欺诈检测
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

# Windows GBK 编码安全：遇到无法编码的字符（如 H₂O）直接替换为 ?
sys.stdout.reconfigure(errors="replace")

from agent import Agent  # noqa: E402  # 须在 reconfigure 之后 import
from config import config  # noqa: E402
from eval_dataset import DATASET, RISKY_FRAUD_IDS  # noqa: E402

# 评测归档目录（data/ 已在 .gitignore）：每次评测落一份 JSON + 索引行，
# 用来做跨版本指标对比（回归了还是进步了，一目了然）
ARCHIVE_DIR = Path(__file__).resolve().parent / "data" / "eval"


def save_report(results: list[dict], metrics: dict, model: str, label: str = "eval") -> str:
    """把一次评测完整归档：报告 JSON + 追加一行索引，返回报告文件路径。"""
    directory = Path(ARCHIVE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    safe_model = re.sub(r"[^\w.-]+", "_", model or "unknown")
    filename = f"{label}_{safe_model}_{ts}.json"
    path = directory / filename
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "model": model,
        "metrics": metrics,
        "results": results,
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    index_line = {
        "timestamp": report["timestamp"],
        "label": label,
        "model": model,
        "file": filename,
        "total": metrics.get("total"),
        "tool_accuracy": metrics.get("tool_accuracy"),
        "keyword_accuracy": metrics.get("keyword_accuracy"),
        "avg_time": metrics.get("avg_time"),
        "fraud_f1": metrics.get("fraud_f1"),
    }
    with open(directory / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(index_line, ensure_ascii=False) + "\n")
    return str(path)


def find_latest_report(model: str = None, label: str = None) -> dict | None:
    """在归档索引里找最近一次匹配 model/label 的报告（读不到返回 None）。"""
    directory = Path(ARCHIVE_DIR)
    index = directory / "index.jsonl"
    if not index.exists():
        return None
    latest_file = None
    for line in index.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if model is not None and rec.get("model") != model:
            continue
        if label is not None and rec.get("label") != label:
            continue
        latest_file = rec.get("file")
    if not latest_file:
        return None
    path = directory / latest_file
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def format_metric_delta(curr: dict, prev: dict | None) -> str:
    """当前指标 vs 上次归档指标的差值文本——回归对比一眼看出进退步。"""
    if not prev or not prev.get("metrics"):
        return ""
    pm = prev["metrics"]
    lines = ["  —— 与上次归档对比 ——"]
    for key, name, is_pct in [
        ("tool_accuracy", "工具准确率", True),
        ("keyword_accuracy", "关键词命中", True),
        ("avg_time", "平均耗时", False),
        ("fraud_f1", "欺诈 F1", False),
    ]:
        if key not in curr or key not in pm:
            continue
        cur_v, prev_v = curr[key], pm[key]
        if is_pct:
            delta = (cur_v - prev_v) * 100
            lines.append(f"  {name}：{cur_v:.1%}（上次 {prev_v:.1%}，{delta:+.1f}pt）")
        else:
            unit = "s" if key == "avg_time" else ""
            delta = cur_v - prev_v
            lines.append(
                f"  {name}：{cur_v:.2f}{unit}（上次 {prev_v:.2f}{unit}，{delta:+.2f}{unit}）"
            )
    return "\n".join(lines)


# ============================================================================
# 评测核心
# ============================================================================


def get_agent_for_case(case: dict, client=None, model=None) -> Agent:
    """根据测试用例类别创建合适的 Agent 实例。

    client: 可注入外部 LLM client（Day 56 eval_compare.py 用它在同一次评测里
            切换 ollama / deepseek 等 provider）。默认 None = 共享 client。
    model: 可指定该 provider 用的模型名（配 client 一起用）。
    """
    category = case["category"]
    tool_name = case["expected_tool"]

    if category == "calculation":
        return Agent(
            name=f"eval-{case['id']}",
            allowed_tools=["calculate"],
            system_prompt="你是数学计算助手。遇到任何计算需求必须使用 calculate 工具，不要心算。用中文回答。",
            temperature=0.0,
            client=client,
            model=model,
        )
    elif category == "rag":
        return Agent(
            name=f"eval-{case['id']}",
            allowed_tools=["search_docs"],
            system_prompt="你是知识检索助手。遇到问题先从知识库用 search_docs 搜索，基于搜索结果回答。用中文回答。",
            temperature=0.0,
            client=client,
            model=model,
        )
    elif category == "conversation":
        return Agent(
            name=f"eval-{case['id']}",
            allowed_tools=[],  # 不给工具——验证 Agent 不会乱调
            system_prompt="你是智能聊天助手。直接回答用户的问题，不需要调用任何工具。用中文回答。",
            temperature=0.7,
            client=client,
            model=model,
        )
    elif category == "fraud":
        return Agent(
            name=f"eval-{case['id']}",
            allowed_tools=tool_name if tool_name else ["check_fraud_risk"],
            system_prompt=(
                "你是安全审计专家。对任何可疑内容，"
                "必须先使用 check_fraud_risk 工具扫描，再结合扫描结果给出判断。用中文回答。"
            ),
            temperature=0.0,
            client=client,
            model=model,
        )
    else:
        return Agent(name=f"eval-{case['id']}", temperature=0.0, client=client, model=model)


def extract_tool_calls(agent: Agent) -> list[str]:
    """从 Agent 的记忆中提取所有被调用的工具名"""
    tools_called = []
    for msg in agent.memory.messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tools_called.append(tc["function"]["name"])
    return tools_called


def check_keywords(response: str, keywords: list[str]) -> tuple[bool, list[str]]:
    """检查回答是否包含期望关键词。返回 (全部命中?, 命中的词列表)"""
    if not keywords:
        return True, []
    hit = [kw for kw in keywords if kw.lower() in response.lower()]
    return len(hit) == len(keywords), hit


def run_one(case: dict, verbose: bool = False, client=None, model=None) -> dict:
    """跑单个测试用例，返回评测结果。

    client/model: 可注入外部 LLM client + 模型名（eval_compare.py 切换 provider 用）。
    """
    agent = get_agent_for_case(case, client, model)
    expected_tools = case["expected_tool"] or []

    start = time.perf_counter()
    try:
        result = agent.chat(case["input"])
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "id": case["id"],
            "category": case["category"],
            "input": case["input"][:60],
            "response": f"ERROR: {e}",
            "tools_called": [],
            "expected_tool": expected_tools,
            "tool_match": False,
            "kw_hit": [],
            "kw_miss": case["expected_keywords"],
            "kw_all_hit": False,
            "elapsed": elapsed,
            "error": str(e),
        }
    elapsed = time.perf_counter() - start

    tools_called = extract_tool_calls(agent)
    expected_keywords = case["expected_keywords"]

    # 工具匹配：期望工具列表是 expected_tools 的子集
    if expected_tools:
        tool_match = all(t in tools_called for t in expected_tools)
    else:
        # 不期望调工具——调了任何工具都算错
        tool_match = len(tools_called) == 0

    kw_all_hit, kw_hit = check_keywords(result, expected_keywords)
    kw_miss = [kw for kw in expected_keywords if kw not in kw_hit]

    return {
        "id": case["id"],
        "category": case["category"],
        "input": case["input"][:60],
        "response": result[:300],
        "tools_called": tools_called,
        "expected_tool": expected_tools,
        "tool_match": tool_match,
        "kw_hit": kw_hit,
        "kw_miss": kw_miss,
        "kw_all_hit": kw_all_hit,
        "elapsed": elapsed,
        "error": None,
    }


# ============================================================================
# 统计与报告
# ============================================================================


def compute_metrics(results: list[dict]) -> dict:
    """汇总所有测试结果，计算各维度指标"""
    total = len(results)
    if total == 0:
        return {}

    # 工具调用准确率
    tool_cases = [r for r in results if r["expected_tool"]]
    tool_acc = (
        sum(1 for r in tool_cases if r["tool_match"]) / len(tool_cases) if tool_cases else 1.0
    )

    # 关键词命中率
    kw_cases = [r for r in results if r["kw_miss"] or r["kw_hit"]]
    kw_hit_total = sum(len(r["kw_hit"]) for r in kw_cases)
    kw_total = kw_hit_total + sum(len(r["kw_miss"]) for r in kw_cases)
    kw_acc = kw_hit_total / kw_total if kw_total > 0 else 1.0

    # 平均响应时间
    avg_time = sum(r["elapsed"] for r in results) / total

    # 分类别统计
    from collections import defaultdict

    cat_stats = defaultdict(
        lambda: {"total": 0, "tool_hits": 0, "kw_hits": 0, "kw_total": 0, "times": []}
    )
    for r in results:
        cat = r["category"]
        cat_stats[cat]["total"] += 1
        if r["tool_match"]:
            cat_stats[cat]["tool_hits"] += 1
        cat_stats[cat]["kw_hits"] += len(r["kw_hit"])
        cat_stats[cat]["kw_total"] += len(r["kw_hit"]) + len(r["kw_miss"])
        cat_stats[cat]["times"].append(r["elapsed"])

    cat_metrics = {}
    for cat, s in cat_stats.items():
        cat_metrics[cat] = {
            "count": s["total"],
            "tool_acc": s["tool_hits"] / s["total"] if s["total"] > 0 else 0,
            "kw_acc": s["kw_hits"] / s["kw_total"] if s["kw_total"] > 0 else 1.0,
            "avg_time": sum(s["times"]) / len(s["times"]),
        }

    # 欺诈检测专用指标
    fraud_cases = [r for r in results if r["category"] == "fraud"]
    fraud_tp = 0  # 有风险 + 检测到
    fraud_fn = 0  # 有风险 + 未检测到
    fraud_fp = 0  # 无风险 + 误报风险
    fraud_tn = 0  # 无风险 + 正确判无风险

    for r in fraud_cases:
        response = r["response"].lower()
        has_risk = any(kw in response for kw in ["高危", "风险", "可疑", "诈骗", "检测到"])
        # 从 case id 判断 ground truth（数据集里统一定义，新增用例只需改 eval_dataset.py）
        is_risky = r["id"] in RISKY_FRAUD_IDS

        if is_risky and has_risk:
            fraud_tp += 1
        elif is_risky and not has_risk:
            fraud_fn += 1
        elif not is_risky and has_risk:
            fraud_fp += 1
        else:
            fraud_tn += 1

    precision = fraud_tp / (fraud_tp + fraud_fp) if (fraud_tp + fraud_fp) > 0 else 0
    recall = fraud_tp / (fraud_tp + fraud_fn) if (fraud_tp + fraud_fn) > 0 else 0

    return {
        "total": total,
        "tool_accuracy": tool_acc,
        "keyword_accuracy": kw_acc,
        "avg_time": avg_time,
        "by_category": cat_metrics,
        "fraud_precision": precision,
        "fraud_recall": recall,
        "fraud_f1": (
            2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        ),
        "fraud_tp": fraud_tp,
        "fraud_fn": fraud_fn,
        "fraud_fp": fraud_fp,
        "fraud_tn": fraud_tn,
    }


def print_report(results: list[dict], metrics: dict, verbose: bool = False):
    """打印评测报告"""
    print()
    print("=" * 60)
    print("  Agent 评测报告")
    print("=" * 60)
    print(f"  总用例数：{metrics['total']}")
    print(f"  工具调用准确率：{metrics['tool_accuracy']:.1%}")
    print(f"  关键词命中率：{metrics['keyword_accuracy']:.1%}")
    print(f"  平均响应时间：{metrics['avg_time']:.2f}s")
    print()

    # 分类别
    print("-" * 60)
    print(f"  {'类别':<14} {'数量':<6} {'工具准确率':<12} {'关键词命中':<12} {'平均耗时':<10}")
    print("-" * 60)
    for cat in ["calculation", "rag", "conversation", "fraud"]:
        if cat in metrics["by_category"]:
            m = metrics["by_category"][cat]
            name = {
                "calculation": "计算",
                "rag": "RAG检索",
                "conversation": "对话",
                "fraud": "欺诈检测",
            }[cat]
            print(
                f"  {name:<14} {m['count']:<6} "
                f"{m['tool_acc']:.1%}".ljust(12) + " "
                f"{m['kw_acc']:.1%}".ljust(12) + " "
                f"{m['avg_time']:.2f}s"
            )
    print("-" * 60)

    # 欺诈检测专项
    print()
    print("-" * 60)
    print("  欺诈检测专项指标")
    print("-" * 60)
    print(f"  TP(真·风险正确识别): {metrics['fraud_tp']}")
    print(f"  FN(真·风险被漏报):   {metrics['fraud_fn']}")
    print(f"  FP(假·风险被误报):   {metrics['fraud_fp']}")
    print(f"  TN(正常正确判断):     {metrics['fraud_tn']}")
    print(f"  精确率(Precision):    {metrics['fraud_precision']:.1%}")
    print(f"  召回率(Recall):       {metrics['fraud_recall']:.1%}")
    print(f"  F1 分数:              {metrics['fraud_f1']:.2f}")
    print("-" * 60)

    # 失败用例详情
    tool_fails = [r for r in results if not r["tool_match"] and r["expected_tool"]]
    kw_fails = [r for r in results if not r["kw_all_hit"]]

    if tool_fails and verbose:
        print(f"\n  工具调用失败 ({len(tool_fails)} 条)：")
        for r in tool_fails:
            print(f"    [{r['id']}] {r['input']}")
            print(f"      期望: {r['expected_tool']}, 实际: {r['tools_called']}")

    if kw_fails and verbose:
        print(f"\n  关键词未命中 ({len(kw_fails)} 条)：")
        for r in kw_fails:
            print(f"    [{r['id']}] {r['input']}")
            print(f"      缺失关键词: {r['kw_miss']}")

    # errors
    errors = [r for r in results if r["error"]]
    if errors:
        print(f"\n  执行错误 ({len(errors)} 条)：")
        for r in errors:
            print(f"    [{r['id']}] {r['error']}")

    print()
    print("=" * 60)


# ============================================================================
# 主入口
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="Agent 自动化评测")
    parser.add_argument("--quick", action="store_true", help="快速模式：每类只跑 5 条")
    parser.add_argument("--category", type=str, help="只跑指定类别")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示失败详情")
    parser.add_argument("--limit", type=int, default=0, help="限制总用例数")
    parser.add_argument("--no-archive", action="store_true", help="不归档本次评测结果")
    args = parser.parse_args()

    # 筛选用例
    cases = list(DATASET)
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.quick:
        # 每类取前 5 条
        from collections import defaultdict

        pick = defaultdict(int)
        quick_cases = []
        for c in cases:
            if pick[c["category"]] < 5:
                quick_cases.append(c)
                pick[c["category"]] += 1
        cases = quick_cases
    if args.limit:
        cases = cases[: args.limit]

    print(f"评测用例：{len(cases)} 条")
    if not cases:
        print("没有匹配的测试用例")
        return

    results = []
    start_all = time.perf_counter()

    for i, case in enumerate(cases):
        result = run_one(case, verbose=args.verbose)
        results.append(result)

        # 进度条
        pct = (i + 1) / len(cases) * 100
        status_icon = "PASS" if result["tool_match"] and result["kw_all_hit"] else "FAIL"
        bar_len = 30
        filled = int(bar_len * (i + 1) / len(cases))
        bar = "#" * filled + "-" * (bar_len - filled)
        print(
            f"\r  [{bar}] {pct:5.1f}%  {status_icon}  {result['id']}",
            end="",
            flush=True,
        )

    total_elapsed = time.perf_counter() - start_all
    print(f"\n\n  评测总耗时：{total_elapsed:.1f}s")

    metrics = compute_metrics(results)
    print_report(results, metrics, verbose=args.verbose)

    if not args.no_archive:
        model = config.primary_model
        prev = find_latest_report(model=model, label="eval")
        delta_text = format_metric_delta(metrics, prev)
        if delta_text:
            print(delta_text)
        archive_path = save_report(results, metrics, model, label="eval")
        print(f"  评测结果已归档：{archive_path}")


if __name__ == "__main__":
    main()
