"""
防骗结果反馈闭环 —— 用户纠错落盘 JSONL，人工复核后补充评测集
================================================================
用户在防骗卡片上点"判断有误"时，把（原始信息 + 模型结论 + 反馈类型 + 备注）
追加写入 data/feedback.jsonl。后续可以：
  1. 定期人工复核这些样本；
  2. 把确认的误报/漏报补进 eval_dataset.py（增加回归用例）；
  3. 据此补充 fraud_rules.py 的规则关键词。
这样评测集就从"静态手写"变成"持续收集改进"的闭环。
"""

import json
import threading
import time
import uuid
from pathlib import Path

from logger import get_logger

logger = get_logger(__name__)

# JSONL 落盘路径（data/ 已在 .gitignore 中，不进 git）
FEEDBACK_PATH = Path(__file__).resolve().parent / "data" / "feedback.jsonl"

# 允许的反馈类型
ALLOWED_FEEDBACK = {
    "false_positive",  # 误报：标记有风险，其实正常
    "false_negative",  # 漏报：标记正常/低风险，其实有风险
    "other",  # 其他
}
_MAX_NOTE_CHARS = 500

_lock = threading.Lock()


def save_feedback(payload: dict) -> dict:
    """追加一条反馈到 JSONL，返回落盘记录（含 id / timestamp）。"""
    record = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "message": str(payload.get("message", ""))[:8000],
        "predicted_level": str(payload.get("predicted_level", ""))[:32],
        "feedback": payload.get("feedback", "other"),
        "note": str(payload.get("note", ""))[:_MAX_NOTE_CHARS],
    }
    path = Path(FEEDBACK_PATH)
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("防骗反馈已记录：%s（id=%s）", record["feedback"], record["id"])
    return record


def load_feedback(limit: int | None = 50, path: Path | str | None = None) -> list[dict]:
    """读取最近 limit 条反馈（limit=None 或 <=0 读取全部；供复核脚本/统计使用）。"""
    target = Path(path) if path is not None else Path(FEEDBACK_PATH)
    if not target.exists():
        return []
    with _lock:
        lines = target.read_text(encoding="utf-8").splitlines()
    if limit is not None and limit > 0:
        lines = lines[-limit:]
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def summarize_feedback(records: list[dict]) -> dict:
    """汇总反馈分布：按反馈类型 / 预测等级 / 待复核样本计数。

    用于复核脚本输出统计：误报（false_positive）用于查规则/阈值是否过严；
    漏报（false_negative）用于补规则或评测集。
    """
    by_type: dict[str, int] = {}
    by_level: dict[str, int] = {}
    for rec in records:
        fb = str(rec.get("feedback") or "other")
        lvl = str(rec.get("predicted_level") or "unknown")
        by_type[fb] = by_type.get(fb, 0) + 1
        by_level[lvl] = by_level.get(lvl, 0) + 1
    return {
        "total": len(records),
        "by_type": by_type,
        "by_predicted_level": by_level,
    }
