"""
反馈复核工具测试 —— load_feedback / summarize_feedback / 筛选导出
"""

import json


def _write_records(path, records):
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )


class TestFeedbackReview:
    def test_load_all_and_limit(self, tmp_path):
        from feedback import load_feedback

        path = tmp_path / "feedback.jsonl"
        _write_records(
            path,
            [
                {"id": "1", "feedback": "false_positive", "predicted_level": "high"},
                {"id": "2", "feedback": "false_negative", "predicted_level": "none"},
                {"id": "3", "feedback": "false_negative", "predicted_level": "low"},
            ],
        )
        assert len(load_feedback(limit=None, path=path)) == 3
        assert len(load_feedback(limit=0, path=path)) == 3
        assert [r["id"] for r in load_feedback(limit=2, path=path)] == ["2", "3"]
        assert load_feedback(path=tmp_path / "missing.jsonl") == []

    def test_summarize_feedback(self):
        from feedback import summarize_feedback

        records = [
            {"feedback": "false_positive", "predicted_level": "high"},
            {"feedback": "false_positive", "predicted_level": "medium"},
            {"feedback": "false_negative", "predicted_level": "none"},
        ]
        summary = summarize_feedback(records)
        assert summary["total"] == 3
        assert summary["by_type"] == {"false_positive": 2, "false_negative": 1}
        assert summary["by_predicted_level"] == {"high": 1, "medium": 1, "none": 1}
        assert summarize_feedback([]) == {
            "total": 0,
            "by_type": {},
            "by_predicted_level": {},
        }

    def test_filter_and_export(self, tmp_path):
        from review_feedback import export_samples, filter_records

        records = [
            {"id": "1", "feedback": "false_positive", "message": "a"},
            {"id": "2", "feedback": "false_negative", "message": "b"},
        ]
        filtered = filter_records(records, "false_negative")
        assert [r["id"] for r in filtered] == ["2"]
        assert filter_records(records, None) == records

        out = tmp_path / "out" / "review.jsonl"
        count = export_samples(records, out)
        assert count == 2
        lines = out.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["id"] for line in lines] == ["1", "2"]
