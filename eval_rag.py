"""
RAG 检索评测 —— 只测检索层（不调 LLM），对比 vector / bm25 / hybrid 三种策略
==========================================================================
为什么单独做一个不调 LLM 的检索评测？
  eval.py 的 RAG 用例跑完整 Agent（LLM 决定调工具 + 改写答案），
  检索好坏被模型行为稀释、跑得慢、结果不稳定。
  检索层应该有自己的快速、确定、可复现的评测基线：
    python eval_rag.py                    # 跑全部策略并对比
    python eval_rag.py --retriever hybrid # 只跑混合检索
    python eval_rag.py --top-k 5 -v       # 看 top-5 + 失败详情

指标：
  Hit@k          前 k 条结果同时满足"来源正确 + 期望关键词全部出现"的比例
  Keyword Recall 期望关键词在前 k 条结果中出现的平均比例
  MRR            第一条相关结果的倒数排名均值（越接近 1 排得越前）
  No-result Acc  反例题返回空结果的比例（防误召回）
  平均耗时       单次检索耗时（ms）——评测期间关闭 Redis 缓存，测真实检索

结果归档到 data/rag_eval/（目录已 gitignore），自动与上一次同策略/同 top_k 对比。
"""

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

from config import config  # noqa: E402
from rag import VectorRAG  # noqa: E402
from rag_eval_dataset import CASES, CORPUS_FILES  # noqa: E402

ARCHIVE_DIR = Path(__file__).resolve().parent / "data" / "rag_eval"
ALL_RETRIEVERS = ["vector", "bm25", "hybrid"]


# ============================================================================
# 构建独立评测知识库（临时目录，不污染 data/rag）
# ============================================================================


def build_eval_rag(corpus_dir: str, retriever: str = "vector") -> VectorRAG:
    """用固定语料在临时目录建一份隔离索引，保证每次评测语料一致。"""
    base = Path(__file__).resolve().parent
    inst = VectorRAG(model_name=config.embedding_model, data_dir=corpus_dir, retriever=retriever)
    for src in CORPUS_FILES:
        path = base / src
        if not path.exists():
            raise FileNotFoundError(f"评测语料缺失：{src}")
        inst.ingest(path.read_text(encoding="utf-8"), source=src)
    return inst


# ============================================================================
# 单条评测 + 指标汇总
# ============================================================================


def evaluate_case(rag_inst: VectorRAG, case: dict, top_k: int = 3) -> dict:
    """跑一条检索用例，返回是否命中 / 关键词召回 / 倒数排名 / 耗时。"""
    started = time.perf_counter()
    results = rag_inst.retrieve(case["query"], top_k=top_k)
    elapsed = time.perf_counter() - started

    base = {
        "id": case["id"],
        "query": case["query"],
        "category": case["category"],
        "expect_empty": case["expect_empty"],
        "elapsed": elapsed,
        "num_results": len(results),
        "top_results": [r[:160] for r in results],
    }

    if case["expect_empty"]:
        # 反例题：期望空结果；返回任何内容都算误召回
        success = len(results) == 0
        return {
            **base,
            "hit": success,
            "kw_hits": [],
            "kw_miss": [],
            "kw_recall": 1.0 if success else 0.0,
            "mrr": 1.0 if success else 0.0,
        }

    expected_source = case["expected_source"]
    keywords = case["expected_keywords"]
    joined = "\n".join(results).lower()
    kw_hits = [kw for kw in keywords if kw.lower() in joined]
    kw_miss = [kw for kw in keywords if kw not in kw_hits]
    kw_recall = len(kw_hits) / len(keywords) if keywords else 1.0

    source_tag = f"[来源：{expected_source}]"
    source_present = any(source_tag in result for result in results)
    hit = source_present and len(kw_hits) == len(keywords)

    mrr = 0.0
    for rank, result in enumerate(results, 1):
        if source_tag in result and (
            not keywords or any(kw.lower() in result.lower() for kw in keywords)
        ):
            mrr = 1.0 / rank
            break

    return {
        **base,
        "hit": hit,
        "kw_hits": kw_hits,
        "kw_miss": kw_miss,
        "kw_recall": kw_recall,
        "mrr": mrr,
    }


def compute_retrieval_metrics(rows: list[dict]) -> dict:
    """汇总各指标 + 分类别统计。"""
    total = len(rows)
    if total == 0:
        return {}
    positives = [r for r in rows if not r["expect_empty"]]
    negatives = [r for r in rows if r["expect_empty"]]

    def _mean(values):
        return sum(values) / len(values) if values else 0.0

    by_cat = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)

    return {
        "total": total,
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in positives]),
        "keyword_recall": _mean([r["kw_recall"] for r in positives]),
        "mrr": _mean([r["mrr"] for r in positives]),
        "no_result_accuracy": (
            _mean([1.0 if r["hit"] else 0.0 for r in negatives]) if negatives else 1.0
        ),
        "avg_time_ms": _mean([r["elapsed"] for r in rows]) * 1000,
        "by_category": {
            cat: {
                "count": len(items),
                "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in items]),
                "keyword_recall": _mean([r["kw_recall"] for r in items]),
                "mrr": _mean([r["mrr"] for r in items]),
            }
            for cat, items in by_cat.items()
        },
    }


# ============================================================================
# 评测执行 / 报告 / 归档对比
# ============================================================================


def run_retriever(
    rag_inst: VectorRAG, retriever: str, cases: list[dict], top_k: int, verbose: bool
) -> tuple[list[dict], dict]:
    rag_inst.set_retriever(retriever)
    # 预热：首次 encode / BM25 建索引的一次性开销不计入单次检索耗时
    rag_inst.retrieve("评测预热", top_k=1)
    rows = []
    for case in cases:
        row = evaluate_case(rag_inst, case, top_k)
        rows.append(row)
        if verbose and not row["hit"]:
            print(f"    [MISS] {row['id']} {row['query']}")
            print(f"           期望关键词：{case['expected_keywords']}，缺：{row['kw_miss']}")
            if row["top_results"]:
                print(f"           top1：{row['top_results'][0]!r}")
            else:
                print("           结果：空")
    return rows, compute_retrieval_metrics(rows)


def print_report(retriever: str, metrics: dict, top_k: int) -> None:
    print(f"  检索策略：{retriever}（top_k={top_k}）")
    print(f"  Hit@{top_k}：{metrics['hit_rate']:.1%}（{metrics['positive_cases']} 正例）")
    print(f"  关键词召回：{metrics['keyword_recall']:.1%}")
    print(f"  MRR：{metrics['mrr']:.3f}")
    print(
        f"  无结果准确率：{metrics['no_result_accuracy']:.1%}"
        f"（{metrics['negative_cases']} 反例）"
    )
    print(f"  平均耗时：{metrics['avg_time_ms']:.2f}ms")
    for cat, cm in metrics["by_category"].items():
        print(
            f"    - {cat:<10} n={cm['count']:<2} "
            f"Hit={cm['hit_rate']:.1%} KwRecall={cm['keyword_recall']:.1%} MRR={cm['mrr']:.3f}"
        )


def save_report(
    results: list[dict], metrics: dict, retriever: str, top_k: int, label: str = "rag-eval"
) -> str:
    """归档本次评测（JSON + index.jsonl 追加一行），返回报告路径。"""
    directory = Path(ARCHIVE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    filename = f"{label}_{retriever}_{ts}.json"
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "retriever": retriever,
        "top_k": top_k,
        "metrics": metrics,
        "results": results,
    }
    (directory / filename).write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    index_line = {
        "timestamp": report["timestamp"],
        "label": label,
        "retriever": retriever,
        "top_k": top_k,
        "file": filename,
        "hit_rate": metrics.get("hit_rate"),
        "keyword_recall": metrics.get("keyword_recall"),
        "mrr": metrics.get("mrr"),
        "no_result_accuracy": metrics.get("no_result_accuracy"),
        "avg_time_ms": metrics.get("avg_time_ms"),
    }
    with open(directory / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(index_line, ensure_ascii=False) + "\n")
    return str(directory / filename)


def find_latest_report(retriever: str, top_k: int, label: str = "rag-eval") -> dict | None:
    """找上一次同策略/同 top_k 的归档报告（读不到返回 None）。"""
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
        if rec.get("retriever") != retriever or rec.get("top_k") != top_k:
            continue
        if rec.get("label") != label:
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
    """与上次归档指标做差值对比，一眼看出进退步。"""
    if not prev or not prev.get("metrics"):
        return ""
    pm = prev["metrics"]
    lines = ["  —— 与上次归档对比 ——"]
    for key, name, is_pct in [
        ("hit_rate", "Hit@k", True),
        ("keyword_recall", "关键词召回", True),
        ("mrr", "MRR", False),
        ("no_result_accuracy", "无结果准确率", True),
        ("avg_time_ms", "平均耗时", False),
    ]:
        if key not in curr or key not in pm:
            continue
        cur_v, prev_v = curr[key], pm[key]
        if is_pct:
            lines.append(
                f"  {name}：{cur_v:.1%}（上次 {prev_v:.1%}，{(cur_v - prev_v) * 100:+.1f}pt）"
            )
        elif key == "avg_time_ms":
            lines.append(f"  {name}：{cur_v:.2f}ms（上次 {prev_v:.2f}ms，{cur_v - prev_v:+.2f}ms）")
        else:
            lines.append(f"  {name}：{cur_v:.3f}（上次 {prev_v:.3f}，{cur_v - prev_v:+.3f}）")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="RAG 检索层评测（对比 vector / bm25 / hybrid）")
    parser.add_argument(
        "--retriever",
        choices=ALL_RETRIEVERS + ["all"],
        default="all",
        help="检索策略（默认 all：三种都跑并对比）",
    )
    parser.add_argument("--top-k", type=int, default=3, help="返回前 k 条（默认 3）")
    parser.add_argument("--verbose", "-v", action="store_true", help="打印未命中详情")
    args = parser.parse_args()

    retrievers = ALL_RETRIEVERS if args.retriever == "all" else [args.retriever]
    cases = CASES
    print(f"检索评测：{len(cases)} 条用例 × {len(retrievers)} 种策略，top_k={args.top_k}")
    print(f"评测语料：{', '.join(CORPUS_FILES)}\n")

    # 评测期间关闭 Redis 缓存：不同策略缓存 key 不串，但缓存命中会掩盖真实耗时
    original_cache_enabled = config.cache_enabled
    config.cache_enabled = False
    summary_rows = []
    try:
        with tempfile.TemporaryDirectory(prefix="rag-eval-") as tmpdir:
            rag_inst = build_eval_rag(tmpdir)
            print(f"语料入库：{len(rag_inst.chunks)} 个文档块\n")
            for retriever in retrievers:
                print("=" * 66)
                rows, metrics = run_retriever(rag_inst, retriever, cases, args.top_k, args.verbose)
                print_report(retriever, metrics, args.top_k)
                prev = find_latest_report(retriever, args.top_k)
                delta = format_metric_delta(metrics, prev)
                if delta:
                    print(delta)
                path = save_report(rows, metrics, retriever, args.top_k)
                print(f"  结果已归档：{path}\n")
                summary_rows.append({"retriever": retriever, **metrics})
    finally:
        config.cache_enabled = original_cache_enabled

    if len(summary_rows) > 1:
        print("=" * 78)
        print("  检索策略对比汇总")
        print("=" * 78)
        print(
            f"  {'策略':<10} {'Hit@k':<9} {'关键词召回':<10} {'MRR':<8} "
            f"{'无结果准确率':<12} {'平均耗时':<9}"
        )
        print("-" * 78)
        for row in summary_rows:
            print(
                f"  {row['retriever']:<10} "
                f"{row['hit_rate']:<9.1%} "
                f"{row['keyword_recall']:<10.1%} "
                f"{row['mrr']:<8.3f} "
                f"{row['no_result_accuracy']:<12.1%} "
                f"{row['avg_time_ms']:.2f}ms"
            )
        print("=" * 78)


if __name__ == "__main__":
    main()
