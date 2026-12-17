"""
防骗规则快路径评测 —— 确定性、不调 LLM、毫秒级
================================================
与 eval.py（端到端 Agent + LLM）互补：
  - eval.py       跑完整防骗链路（20 条欺诈用例，慢，依赖模型）
  - eval_fraud.py 直接测确定性快路径 assess_listing_fast(..., with_price=False)（121 条）

指标：
  - 风险二分类（有风险 vs 正常）Precision / Recall / F1
  - 风险等级完全匹配率（high / medium / none）
  - 规则级多标签 micro Precision / Recall / F1（expected_rules vs predicted_rules）
  - 正常样本误报数（正常描述被标成有风险/命中规则）
  - 平均耗时（ms）
结果归档 data/fraud_eval/（已 gitignore），自动与上次归档对比。

用法：
  python eval_fraud.py
  python eval_fraud.py -v          # 显示未命中/误报详情
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

from fraud_eval_dataset import CASES  # noqa: E402
from fraud_pipeline import assess_listing_fast  # noqa: E402

ARCHIVE_DIR = Path(__file__).resolve().parent / "data" / "fraud_eval"
LABEL = "fraud-eval-121"


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def evaluate_case(case: dict) -> dict:
    started = time.perf_counter()
    fast = assess_listing_fast(case["text"], with_price=False)
    elapsed = time.perf_counter() - started

    expected_rules = set(case["expected_rules"])
    predicted_rules = {hit["rule"] for hit in fast["hits"]}
    expected_risky = case["expected_level"] != "none"
    predicted_risky = fast["alert_level"] != "none"

    return {
        "id": case["id"],
        "text": case["text"][:100],
        "expected_level": case["expected_level"],
        "predicted_level": fast["alert_level"],
        "level_match": fast["alert_level"] == case["expected_level"],
        "expected_rules": sorted(expected_rules),
        "predicted_rules": sorted(predicted_rules),
        "rule_tp": sorted(expected_rules & predicted_rules),
        "rule_fp": sorted(predicted_rules - expected_rules),
        "rule_fn": sorted(expected_rules - predicted_rules),
        "risk_tp": expected_risky and predicted_risky,
        "risk_fp": (not expected_risky) and predicted_risky,
        "risk_tn": (not expected_risky) and (not predicted_risky),
        "risk_fn": expected_risky and (not predicted_risky),
        "elapsed": elapsed,
    }


def compute_metrics(rows: list[dict]) -> dict:
    total = len(rows)
    if total == 0:
        return {}
    tp = sum(1 for r in rows if r["risk_tp"])
    fp = sum(1 for r in rows if r["risk_fp"])
    tn = sum(1 for r in rows if r["risk_tn"])
    fn = sum(1 for r in rows if r["risk_fn"])
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * precision * recall, precision + recall)

    rule_tp = sum(len(r["rule_tp"]) for r in rows)
    rule_fp = sum(len(r["rule_fp"]) for r in rows)
    rule_fn = sum(len(r["rule_fn"]) for r in rows)
    rule_precision = _ratio(rule_tp, rule_tp + rule_fp)
    rule_recall = _ratio(rule_tp, rule_tp + rule_fn)
    rule_f1 = _ratio(2 * rule_precision * rule_recall, rule_precision + rule_recall)

    # 正常样本误报就是二分类的 FP（expected_level=none 却判为有风险）
    normal_fp = fp
    return {
        "total": total,
        "level_accuracy": _ratio(sum(1 for r in rows if r["level_match"]), total),
        "risk_precision": precision,
        "risk_recall": recall,
        "risk_f1": f1,
        "risk_tp": tp,
        "risk_fp": fp,
        "risk_tn": tn,
        "risk_fn": fn,
        "rule_precision": rule_precision,
        "rule_recall": rule_recall,
        "rule_f1": rule_f1,
        "rule_exact_rate": _ratio(
            sum(1 for r in rows if not r["rule_fp"] and not r["rule_fn"]), total
        ),
        "normal_false_positive": normal_fp,
        "avg_time_ms": _ratio(sum(r["elapsed"] for r in rows), total) * 1000,
    }


def print_report(metrics: dict) -> None:
    print(f"  用例数：{metrics['total']}（正常 {metrics['risk_tn'] + metrics['risk_fp']}）")
    print(
        f"  风险二分类：Precision {metrics['risk_precision']:.1%} ｜ "
        f"Recall {metrics['risk_recall']:.1%} ｜ F1 {metrics['risk_f1']:.3f}"
    )
    print(
        f"  规则级多标签：Precision {metrics['rule_precision']:.1%} ｜ "
        f"Recall {metrics['rule_recall']:.1%} ｜ F1 {metrics['rule_f1']:.3f} ｜ "
        f"完全匹配 {metrics['rule_exact_rate']:.1%}"
    )
    print(f"  风险等级完全匹配率：{metrics['level_accuracy']:.1%}")
    print(f"  正常样本误报数：{metrics['normal_false_positive']}")
    print(f"  平均耗时：{metrics['avg_time_ms']:.3f}ms")


def save_report(
    results: list[dict], metrics: dict, label: str = LABEL, text_version: str = "v1"
) -> str:
    directory = Path(ARCHIVE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    filename = f"{label}_{ts}.json"
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "dataset": text_version,
        "metrics": metrics,
        "results": results,
    }
    (directory / filename).write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    index_line = {
        "timestamp": report["timestamp"],
        "label": label,
        "file": filename,
        **{
            k: metrics.get(k)
            for k in (
                "total",
                "level_accuracy",
                "risk_precision",
                "risk_recall",
                "risk_f1",
                "rule_f1",
                "normal_false_positive",
                "avg_time_ms",
            )
        },
    }
    with open(directory / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(index_line, ensure_ascii=False) + "\n")
    return str(directory / filename)


def find_latest_report(label: str = LABEL) -> dict | None:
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
    if not prev or not prev.get("metrics"):
        return ""
    pm = prev["metrics"]
    lines = ["  —— 与上次归档对比 ——"]
    for key, name, is_pct in [
        ("risk_precision", "风险 Precision", True),
        ("risk_recall", "风险 Recall", True),
        ("risk_f1", "风险 F1", False),
        ("rule_f1", "规则 F1", False),
        ("level_accuracy", "等级匹配率", True),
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
            lines.append(f"  {name}：{cur_v:.3f}ms（上次 {prev_v:.3f}ms，{cur_v - prev_v:+.3f}ms）")
        else:
            lines.append(f"  {name}：{cur_v:.3f}（上次 {prev_v:.3f}，{cur_v - prev_v:+.3f}）")
    return "\n".join(lines)


def runner(verbose: bool = False) -> tuple[list[dict], dict]:
    rows = [evaluate_case(case) for case in CASES]
    metrics = compute_metrics(rows)
    if verbose:
        for row in rows:
            if row["level_match"]:
                continue
            print(f"    [MISS] {row['id']} {row['text'][:60]}")
            print(
                f"           期望 {row['expected_level']} {row['expected_rules']} ｜ "
                f"实际 {row['predicted_level']} {row['predicted_rules']}"
            )
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description="防骗规则快路径评测（121 条，不调 LLM）")
    parser.add_argument("--verbose", "-v", action="store_true", help="打印未命中/误报详情")
    args = parser.parse_args()

    print(f"防骗规则快路径评测：{len(CASES)} 条用例（with_price=False，纯规则）")
    rows, metrics = runner(args.verbose)
    print_report(metrics)
    prev = find_latest_report()
    delta = format_metric_delta(metrics, prev)
    if delta:
        print(delta)
    path = save_report(rows, metrics)
    print(f"  结果已归档：{path}")


if __name__ == "__main__":
    main()
