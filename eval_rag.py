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

指标（按 group 分开统计，不把通用文档能力混进防骗指标）：
  fraud_price  —— 防骗核心比价检索（Hit@k / Keyword Recall / MRR + direct/paraphrase/attribute 细分）
  general_docs —— 通用知识库/框架文档检索能力（Hit@k / Keyword Recall / MRR）
  negative     —— 反例题（域外 + 同域难负例）：无结果准确率（防误召回）
  平均耗时     —— 单次检索耗时（ms），评测期间关闭 Redis 缓存，测真实检索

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
LABEL = "rag-eval-150"
POSITIVE_GROUPS = ["fraud_price", "general_docs"]
NEGATIVE_SUBCATEGORIES = ["domain_out", "hard_negative"]
# 固定汇报 Hit@1 / Hit@3 / Hit@5（每次评测多取到 5 条候选，再按前缀切分算各 cutoff）
EVAL_CUTOFFS = (1, 3, 5)
DEFAULT_REPEAT = 3  # 每条用例计时重复次数（取 P50/P95，避免单次抖动）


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
    """跑一条检索用例：Hit@1/3/5、关键词召回、MRR@k、耗时。

    一次多取 max(5, top_k) 条结果，再按前缀算各 cutoff（Hit@1 是 Hit@3 的子集）。
    """
    fetch_k = max(EVAL_CUTOFFS + (top_k,))
    started = time.perf_counter()
    results = rag_inst.retrieve(case["query"], top_k=fetch_k)
    elapsed = time.perf_counter() - started

    base = {
        "id": case["id"],
        "query": case["query"],
        "category": case["category"],
        "subcategory": case.get("subcategory", ""),
        "expect_empty": case["expect_empty"],
        "elapsed": elapsed,
        "num_results": len(results),
        "top_results": [r[:160] for r in results[:fetch_k]],
    }

    if case["expect_empty"]:
        # 反例题：期望空结果；返回任何内容都算误召回（所有 cutoff 一视同仁）
        success = len(results) == 0
        return {
            **base,
            "hit": success,
            "hit_at_1": success,
            "hit_at_3": success,
            "hit_at_5": success,
            "kw_hits": [],
            "kw_miss": [],
            "kw_recall": 1.0 if success else 0.0,
            "mrr": 1.0 if success else 0.0,
        }

    expected_source = case["expected_source"]
    keywords = case["expected_keywords"]
    source_tag = f"[来源：{expected_source}]"

    def _hit_at(cutoff: int) -> bool:
        subset = results[:cutoff]
        if not subset:
            return False
        joined_subset = "\n".join(subset).lower()
        return any(source_tag in result for result in subset) and all(
            kw.lower() in joined_subset for kw in keywords
        )

    top_results = results[:top_k]
    joined = "\n".join(top_results).lower()
    kw_hits = [kw for kw in keywords if kw.lower() in joined]
    kw_miss = [kw for kw in keywords if kw not in kw_hits]
    kw_recall = len(kw_hits) / len(keywords) if keywords else 1.0
    hit = _hit_at(top_k)

    # MRR@k：第一条相关结果的倒数排名（相关 = 来源正确且含任一期望关键词）
    mrr = 0.0
    for rank, result in enumerate(top_results, 1):
        if source_tag in result and (
            not keywords or any(kw.lower() in result.lower() for kw in keywords)
        ):
            mrr = 1.0 / rank
            break

    return {
        **base,
        "hit": hit,
        "hit_at_1": _hit_at(1),
        "hit_at_3": _hit_at(3),
        "hit_at_5": _hit_at(5),
        "kw_hits": kw_hits,
        "kw_miss": kw_miss,
        "kw_recall": kw_recall,
        "mrr": mrr,
    }


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _percentile_ms(values_seconds: list[float], pct: float) -> float:
    """线性插值百分位（values 单位秒，返回毫秒）。"""
    if not values_seconds:
        return 0.0
    ordered = sorted(values_seconds)
    rank = (len(ordered) - 1) * pct / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    value = ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
    return value * 1000


def _positive_group_metrics(items: list[dict]) -> dict:
    return {
        "count": len(items),
        "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in items]),
        "hit_at_1": _mean([1.0 if r.get("hit_at_1", r["hit"]) else 0.0 for r in items]),
        "hit_at_3": _mean([1.0 if r.get("hit_at_3", r["hit"]) else 0.0 for r in items]),
        "hit_at_5": _mean([1.0 if r.get("hit_at_5", r["hit"]) else 0.0 for r in items]),
        "keyword_recall": _mean([r["kw_recall"] for r in items]),
        "mrr": _mean([r["mrr"] for r in items]),
    }


def _negative_group_metrics(items: list[dict]) -> dict:
    return {
        "count": len(items),
        "no_result_accuracy": _mean([1.0 if r["hit"] else 0.0 for r in items]),
    }


def compute_retrieval_metrics(rows: list[dict]) -> dict:
    """按业务分组汇总：fraud_price / general_docs 分开；negative 看无结果准确率。"""
    total = len(rows)
    if total == 0:
        return {}
    positives = [r for r in rows if not r["expect_empty"]]
    negatives = [r for r in rows if r["expect_empty"]]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    by_sub: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)
        if row.get("subcategory"):
            by_sub[row["subcategory"]].append(row)

    category_metrics = {}
    for cat, items in by_cat.items():
        if all(r["expect_empty"] for r in items):
            category_metrics[cat] = _negative_group_metrics(items)
        else:
            category_metrics[cat] = _positive_group_metrics(items)

    subcategory_metrics = {}
    for sub, items in by_sub.items():
        if all(r["expect_empty"] for r in items):
            subcategory_metrics[sub] = _negative_group_metrics(items)
        else:
            subcategory_metrics[sub] = _positive_group_metrics(items)

    # 反例组额外把域外/难负例拆开，方便一眼看出"不误召回域外"vs"同域难负例"
    negative_group = dict(category_metrics.get("negative", {}))
    for sub in NEGATIVE_SUBCATEGORIES:
        if sub in subcategory_metrics:
            negative_group[f"{sub}_accuracy"] = subcategory_metrics[sub]["no_result_accuracy"]

    # 计时：优先使用重复多次的 elapsed_runs；兼容旧行只有 elapsed
    all_elapsed = [t for r in rows for t in (r.get("elapsed_runs") or [r["elapsed"]])]
    return {
        "total": total,
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "avg_time_ms": _mean(all_elapsed) * 1000,
        "p50_time_ms": _percentile_ms(all_elapsed, 50),
        "p95_time_ms": _percentile_ms(all_elapsed, 95),
        "fraud_price": category_metrics.get("fraud_price", {}),
        "general_docs": category_metrics.get("general_docs", {}),
        "negative": negative_group,
        "by_category": category_metrics,
        "by_subcategory": subcategory_metrics,
    }


# ============================================================================
# 评测执行 / 报告 / 归档对比
# ============================================================================


def run_retriever(
    rag_inst: VectorRAG,
    retriever: str,
    cases: list[dict],
    top_k: int,
    verbose: bool,
    repeat: int = DEFAULT_REPEAT,
) -> tuple[list[dict], dict]:
    rag_inst.set_retriever(retriever)
    # 预热：首次 encode / BM25 建索引的一次性开销不计入单次检索耗时
    rag_inst.retrieve("评测预热", top_k=1)
    rows = []
    for case in cases:
        runs = []
        row = None
        for _ in range(max(1, repeat)):
            row = evaluate_case(rag_inst, case, top_k)
            runs.append(row["elapsed"])
        row["elapsed_runs"] = runs
        row["elapsed"] = sorted(runs)[len(runs) // 2]  # 单条耗时取中位，聚合另算 P50/P95
        rows.append(row)
        if verbose and not row["hit"]:
            print(f"    [MISS] {row['id']} {row['query']}")
            print(f"           期望关键词：{case['expected_keywords']}，缺：{row['kw_miss']}")
            if row["top_results"]:
                print(f"           top1：{row['top_results'][0]!r}")
            else:
                print("           结果：空")
    return rows, compute_retrieval_metrics(rows)


def _hits_text(group: dict) -> str:
    return (
        f"{group.get('hit_at_1', 0):.1%}/{group.get('hit_at_3', 0):.1%}/"
        f"{group.get('hit_at_5', 0):.1%}"
    )


def print_report(retriever: str, metrics: dict, top_k: int) -> None:
    print(f"  检索策略：{retriever}（top_k={top_k}）")
    print(
        f"  耗时：平均 {metrics['avg_time_ms']:.2f}ms ｜ "
        f"P50 {metrics['p50_time_ms']:.2f}ms ｜ P95 {metrics['p95_time_ms']:.2f}ms"
        f"（共 {metrics['total']} 条 × 多次计时）"
    )

    fraud = metrics.get("fraud_price", {})
    if fraud:
        print(f"\n  【防骗核心：市场价比价 fraud_price】n={fraud['count']}")
        print(
            f"    Hit@1/3/5 {_hits_text(fraud)} ｜ 关键词召回 {fraud['keyword_recall']:.1%}"
            f" ｜ MRR@{top_k} {fraud['mrr']:.3f}"
        )
        for sub in ("direct", "paraphrase", "attribute"):
            sm = metrics["by_subcategory"].get(sub)
            if sm:
                print(
                    f"      - {sub:<10} n={sm['count']:<2} Hit@1/3/5={_hits_text(sm)} "
                    f"KwRecall={sm['keyword_recall']:.1%} MRR={sm['mrr']:.3f}"
                )

    docs = metrics.get("general_docs", {})
    if docs:
        print(f"\n  【框架能力：通用文档 general_docs（不计入防骗指标）】n={docs['count']}")
        print(
            f"    Hit@1/3/5 {_hits_text(docs)} ｜ 关键词召回 {docs['keyword_recall']:.1%}"
            f" ｜ MRR@{top_k} {docs['mrr']:.3f}"
        )

    neg = metrics.get("negative", {})
    if neg:
        print(f"\n  【反例 negative（期望不召回）】n={neg['count']}")
        print(f"    无结果准确率 {neg['no_result_accuracy']:.1%}")
        for sub in NEGATIVE_SUBCATEGORIES:
            key = f"{sub}_accuracy"
            if key in neg:
                print(f"      - {sub:<14} 无结果准确率 {neg[key]:.1%}")


def _flat_index_metrics(metrics: dict) -> dict:
    """把分组指标拍平成一行写入 index.jsonl，方便肉眼扫归档。"""
    fraud = metrics.get("fraud_price", {})
    docs = metrics.get("general_docs", {})
    neg = metrics.get("negative", {})
    return {
        "fraud_hit_rate": fraud.get("hit_rate"),
        "fraud_hit_at_1": fraud.get("hit_at_1"),
        "fraud_hit_at_3": fraud.get("hit_at_3"),
        "fraud_hit_at_5": fraud.get("hit_at_5"),
        "fraud_keyword_recall": fraud.get("keyword_recall"),
        "fraud_mrr": fraud.get("mrr"),
        "docs_hit_rate": docs.get("hit_rate"),
        "docs_hit_at_1": docs.get("hit_at_1"),
        "docs_hit_at_3": docs.get("hit_at_3"),
        "docs_hit_at_5": docs.get("hit_at_5"),
        "docs_keyword_recall": docs.get("keyword_recall"),
        "docs_mrr": docs.get("mrr"),
        "negative_no_result_accuracy": neg.get("no_result_accuracy"),
        "domain_out_accuracy": neg.get("domain_out_accuracy"),
        "hard_negative_accuracy": neg.get("hard_negative_accuracy"),
        "avg_time_ms": metrics.get("avg_time_ms"),
        "p50_time_ms": metrics.get("p50_time_ms"),
        "p95_time_ms": metrics.get("p95_time_ms"),
    }


def save_report(
    results: list[dict], metrics: dict, retriever: str, top_k: int, label: str = LABEL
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
        **_flat_index_metrics(metrics),
    }
    with open(directory / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(index_line, ensure_ascii=False) + "\n")
    return str(directory / filename)


def find_latest_report(retriever: str, top_k: int, label: str = LABEL) -> dict | None:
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
    """与上次归档指标按组做差值对比（缺失组跳过，兼容旧归档）。"""
    if not prev or not prev.get("metrics"):
        return ""
    pm = prev["metrics"]
    lines = ["  —— 与上次归档对比 ——"]

    def _delta_line(group: str, key: str, name: str, is_pct: bool):
        cur_g = curr.get(group) or {}
        prev_g = pm.get(group) or {}
        if key not in cur_g or key not in prev_g:
            return
        cur_v, prev_v = cur_g[key], prev_g[key]
        if is_pct:
            lines.append(
                f"  {name}：{cur_v:.1%}（上次 {prev_v:.1%}，{(cur_v - prev_v) * 100:+.1f}pt）"
            )
        else:
            lines.append(f"  {name}：{cur_v:.3f}（上次 {prev_v:.3f}，{cur_v - prev_v:+.3f}）")

    _delta_line("fraud_price", "hit_at_1", "防骗 Hit@1", True)
    _delta_line("fraud_price", "hit_at_3", "防骗 Hit@3", True)
    _delta_line("fraud_price", "hit_at_5", "防骗 Hit@5", True)
    _delta_line("fraud_price", "keyword_recall", "防骗 关键词召回", True)
    _delta_line("fraud_price", "mrr", "防骗 MRR", False)
    _delta_line("general_docs", "hit_at_1", "通用文档 Hit@1", True)
    _delta_line("general_docs", "hit_at_3", "通用文档 Hit@3", True)
    _delta_line("general_docs", "hit_at_5", "通用文档 Hit@5", True)
    _delta_line("general_docs", "mrr", "通用文档 MRR", False)
    _delta_line("negative", "no_result_accuracy", "反例 无结果准确率", True)
    _delta_line("negative", "domain_out_accuracy", "域外反例准确率", True)
    _delta_line("negative", "hard_negative_accuracy", "难负例准确率", True)
    for key, name in (("p50_time_ms", "P50 耗时"), ("p95_time_ms", "P95 耗时")):
        cur_t, prev_t = curr.get(key), pm.get(key)
        if cur_t is not None and prev_t is not None:
            lines.append(f"  {name}：{cur_t:.2f}ms（上次 {prev_t:.2f}ms，{cur_t - prev_t:+.2f}ms）")
    cur_avg, prev_avg = curr.get("avg_time_ms"), pm.get("avg_time_ms")
    if cur_avg is not None and prev_avg is not None:
        lines.append(
            f"  平均耗时：{cur_avg:.2f}ms（上次 {prev_avg:.2f}ms，{cur_avg - prev_avg:+.2f}ms）"
        )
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
    parser.add_argument(
        "--repeat", type=int, default=DEFAULT_REPEAT, help="每条用例计时重复次数（默认 3）"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="打印未命中详情")
    args = parser.parse_args()

    retrievers = ALL_RETRIEVERS if args.retriever == "all" else [args.retriever]
    cases = CASES
    print(
        f"检索评测：{len(cases)} 条用例 × {len(retrievers)} 种策略，"
        f"top_k={args.top_k}，计时重复 {args.repeat} 次"
    )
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
                rows, metrics = run_retriever(
                    rag_inst, retriever, cases, args.top_k, args.verbose, repeat=args.repeat
                )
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
        print("=" * 112)
        print("  检索策略对比汇总（防骗比价 / 通用文档 / 反例 分开看；Hit@1/3/5，耗时 P50/P95）")
        print("=" * 112)
        print(
            f"  {'策略':<8} {'防骗 Hit@1/3/5':<19} {'防骗MRR':<8} "
            f"{'通用 Hit@1/3/5':<19} {'通用MRR':<8} "
            f"{'域外反例':<8} {'难负例':<8} {'P50/P95':<16}"
        )
        print("-" * 112)
        for row in summary_rows:
            fraud = row.get("fraud_price", {})
            docs = row.get("general_docs", {})
            neg = row.get("negative", {})
            print(
                f"  {row['retriever']:<8} "
                f"{_hits_text(fraud):<19} "
                f"{fraud.get('mrr', 0):<9.3f} "
                f"{_hits_text(docs):<19} "
                f"{docs.get('mrr', 0):<9.3f} "
                f"{neg.get('domain_out_accuracy', 0):<9.1%} "
                f"{neg.get('hard_negative_accuracy', 0):<9.1%} "
                f"{row['p50_time_ms']:.1f}/{row['p95_time_ms']:.1f}ms"
            )
        print("=" * 112)


if __name__ == "__main__":
    main()
