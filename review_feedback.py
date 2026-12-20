"""
防骗反馈复核小工具 —— 统计 data/feedback.jsonl，导出可复核样本
================================================================
用户在前端防骗卡片点"判断有误" → POST /fraud/feedback → data/feedback.jsonl。
本脚本用于定期复核：
  python review_feedback.py                       # 看反馈分布 + 最近反馈摘要
  python review_feedback.py --type false_negative # 只看漏报样本
  python review_feedback.py --export review.jsonl # 导出筛选后的样本，人工复核后补进
                                                   # fraud_rules.py / fraud_eval_dataset.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

from feedback import load_feedback, summarize_feedback  # noqa: E402

TYPE_LABELS = {
    "false_positive": "误报（标了有风险，其实正常）",
    "false_negative": "漏报（标了正常/低风险，其实有风险）",
    "other": "其他",
}


def filter_records(records: list[dict], feedback_type: str | None) -> list[dict]:
    if not feedback_type:
        return records
    return [r for r in records if r.get("feedback") == feedback_type]


def export_samples(records: list[dict], path: str | Path) -> int:
    """把待复核样本导出为 JSONL（每行一条，方便贴进标注/评测集流程）。"""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description="防骗反馈复核：统计分布 + 筛选/导出样本")
    parser.add_argument("--path", default=None, help="反馈文件路径（默认 data/feedback.jsonl）")
    parser.add_argument(
        "--type",
        choices=sorted(TYPE_LABELS),
        default=None,
        help="只筛选某类反馈（false_positive / false_negative / other）",
    )
    parser.add_argument("--limit", type=int, default=0, help="最多读取条数（0=全部）")
    parser.add_argument("--show", type=int, default=5, help="终端展示最近几条样本（默认 5）")
    parser.add_argument("--export", default=None, help="把筛选结果导出为 JSONL 文件")
    args = parser.parse_args()

    limit = args.limit if args.limit > 0 else None
    records = load_feedback(limit=limit, path=args.path)
    if not records:
        print("暂无反馈记录（data/feedback.jsonl 为空或不存在）。")
        return

    summary = summarize_feedback(records)
    print(f"反馈总数：{summary['total']}")
    print("按反馈类型：")
    for fb, count in sorted(summary["by_type"].items()):
        print(f"  - {fb:<15} {count:>3}  {TYPE_LABELS.get(fb, '')}")
    print("按预测风险等级：")
    for level, count in sorted(summary["by_predicted_level"].items()):
        print(f"  - {level:<8} {count}")

    filtered = filter_records(records, args.type)
    if args.type:
        print(f"\n筛选 [{args.type}]：{len(filtered)} 条")
    if args.show > 0:
        for rec in filtered[-args.show :]:
            print(
                f"  [{rec.get('id', '?')}] {rec.get('feedback', '?')} / "
                f"{rec.get('predicted_level', '?')}｜{str(rec.get('message', ''))[:60]}"
                + (f"｜备注：{rec.get('note')}" if rec.get("note") else "")
            )

    if args.export:
        count = export_samples(filtered, args.export)
        print(f"\n已导出 {count} 条到 {args.export}（人工复核后可补进规则/评测集）")


if __name__ == "__main__":
    main()
