"""
Day 56：多 Provider 对比评测 —— 本地 Ollama vs 云端 DeepSeek
=============================================================
用同一套评测用例，分别跑多个模型 provider，输出对比表。
证明 Agent 框架不只绑死本地小模型——换 LLM 后端零改动。

复用 eval.py 的 run_one / compute_metrics / print_report，
只是每个 provider 用独立的 OpenAI client（Agent(client=...) 注入）。

用法：
  python eval_compare.py            # 全量 110 条 × 每个 provider
  python eval_compare.py --quick    # 每类 5 条（推荐，省时省钱）
  python eval_compare.py --category fraud   # 只跑欺诈类

provider：
  ollama   → 本地（读 config 的 base_url/api_key/model，默认 localhost:11434）
  deepseek → 云端（需在 .env 配 DEEPSEEK_API_KEY，否则自动跳过）
"""

import argparse
import sys
import time

sys.stdout.reconfigure(errors="replace")

from openai import OpenAI  # noqa: E402  # 须在 reconfigure 之后 import

from config import config  # noqa: E402
from eval import (  # noqa: E402
    compute_metrics,
    find_latest_report,
    format_metric_delta,
    print_report,
    run_one,
    save_report,
)
from eval_dataset import DATASET  # noqa: E402


def _providers() -> list[dict]:
    """返回可用的 provider 列表。deepseek 没配 key 就跳过。"""
    providers = [
        {
            "name": "ollama",
            "client": None,  # None = 共享 client（读 config 本地配置）
            "model": config.primary_model,
            "desc": f"本地 Ollama ({config.primary_model})",
        }
    ]
    if config.deepseek_api_key:
        providers.append(
            {
                "name": "deepseek",
                "client": OpenAI(
                    api_key=config.deepseek_api_key, base_url=config.deepseek_base_url
                ),
                "model": config.deepseek_model,
                "desc": f"云端 DeepSeek ({config.deepseek_model})",
            }
        )
    else:
        print("[跳过] 未配置 DEEPSEEK_API_KEY，只跑本地 ollama。")
    return providers


def _select_cases(args) -> list[dict]:
    """复用 eval.py 的筛选逻辑：--category / --quick / --limit"""
    cases = list(DATASET)
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.quick:
        from collections import defaultdict

        pick = defaultdict(int)
        quick = []
        for c in cases:
            if pick[c["category"]] < 5:
                quick.append(c)
                pick[c["category"]] += 1
        cases = quick
    if args.limit:
        cases = cases[: args.limit]
    return cases


def run_provider(prov: dict, cases: list[dict], verbose: bool) -> tuple:
    """跑一个 provider 的全部用例，返回 (results, metrics, 总耗时)"""
    results = []
    start_all = time.perf_counter()

    for i, case in enumerate(cases):
        result = run_one(case, verbose=verbose, client=prov["client"], model=prov["model"])
        results.append(result)
        # 进度条
        pct = (i + 1) / len(cases) * 100
        status = "PASS" if result["tool_match"] and result["kw_all_hit"] else "FAIL"
        bar = "#" * int(30 * (i + 1) / len(cases)) + "-" * (30 - int(30 * (i + 1) / len(cases)))
        print(f"\r  [{bar}] {pct:5.1f}%  {status}  {result['id']}", end="", flush=True)

    elapsed = time.perf_counter() - start_all
    print(f"\n  耗时：{elapsed:.1f}s")
    return results, compute_metrics(results), elapsed


def main():
    parser = argparse.ArgumentParser(description="多 Provider 对比评测")
    parser.add_argument("--quick", action="store_true", help="每类只跑 5 条（推荐）")
    parser.add_argument("--category", type=str, help="只跑指定类别")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示失败详情")
    parser.add_argument("--limit", type=int, default=0, help="限制总用例数")
    args = parser.parse_args()

    cases = _select_cases(args)
    if not cases:
        print("没有匹配的测试用例")
        return

    providers = _providers()
    print(f"评测用例：{len(cases)} 条 × {len(providers)} 个 provider\n")

    rows = []
    for prov in providers:
        print(f"\n{'='*70}\n  Provider: {prov['desc']}\n{'='*70}")
        results, metrics, elapsed = run_provider(prov, cases, args.verbose)
        print_report(results, metrics, verbose=args.verbose)
        # 归档 + 与上次同 provider 同 label 的归档对比
        label = f"compare-{prov['name']}"
        prev = find_latest_report(model=prov["model"], label=label)
        delta_text = format_metric_delta(metrics, prev)
        if delta_text:
            print(delta_text)
        archive_path = save_report(results, metrics, prov["model"], label=label)
        print(f"  评测结果已归档：{archive_path}")
        rows.append(
            {
                "name": prov["name"],
                "model": prov["model"],
                "tool_acc": metrics["tool_accuracy"],
                "kw_acc": metrics["keyword_accuracy"],
                "avg_time": metrics["avg_time"],
                "total_time": elapsed,
            }
        )

    # ====== 对比表 ======
    print(f"\n\n{'='*70}")
    print("  Provider 对比汇总")
    print("=" * 70)
    print(f"  {'Provider':<10} {'模型':<18} {'工具准确率':<10} {'关键词命中':<10} {'平均耗时':<10}")
    print("-" * 70)
    for r in rows:
        print(
            f"  {r['name']:<10} {r['model']:<18} "
            f"{r['tool_acc']:.1%}".ljust(12)
            + f"{r['kw_acc']:.1%}".ljust(12)
            + f"{r['avg_time']:.2f}s"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
