"""评测归档回归测试：报告落盘 / 最近一次检索 / 指标对比"""


class TestEvalArchive:
    def test_save_and_find_latest(self, tmp_path, monkeypatch):
        import eval as eval_mod

        monkeypatch.setattr(eval_mod, "ARCHIVE_DIR", tmp_path)
        metrics = {
            "total": 3,
            "tool_accuracy": 0.9,
            "keyword_accuracy": 0.8,
            "avg_time": 5.0,
            "fraud_f1": 0.85,
        }
        path = eval_mod.save_report([{"id": "1"}], metrics, "qwen2.5:7b", label="eval")
        assert path.endswith(".json")
        loaded = eval_mod.find_latest_report(model="qwen2.5:7b", label="eval")
        assert loaded is not None
        assert loaded["metrics"]["tool_accuracy"] == 0.9
        assert loaded["results"][0]["id"] == "1"

    def test_filters_by_model_and_label(self, tmp_path, monkeypatch):
        import eval as eval_mod

        monkeypatch.setattr(eval_mod, "ARCHIVE_DIR", tmp_path)
        m = {
            "total": 1,
            "tool_accuracy": 1.0,
            "keyword_accuracy": 1.0,
            "avg_time": 1.0,
            "fraud_f1": 1.0,
        }
        eval_mod.save_report([], m, "model-a", label="eval")
        eval_mod.save_report([], m, "model-b", label="compare-deepseek")
        assert (
            eval_mod.find_latest_report(model="model-b", label="compare-deepseek")["model"]
            == "model-b"
        )
        assert eval_mod.find_latest_report(model="model-a", label="eval")["model"] == "model-a"
        assert eval_mod.find_latest_report(model="model-c") is None

    def test_format_metric_delta_shows_improvement(self):
        import eval as eval_mod

        prev = {
            "metrics": {
                "tool_accuracy": 0.8,
                "keyword_accuracy": 0.5,
                "avg_time": 6.0,
                "fraud_f1": 0.7,
            }
        }
        curr = {
            "tool_accuracy": 0.9,
            "keyword_accuracy": 0.6,
            "avg_time": 5.0,
            "fraud_f1": 0.8,
        }
        text = eval_mod.format_metric_delta(curr, prev)
        assert "+10.0pt" in text
        assert "-1.00s" in text
        assert "+0.10" in text

    def test_format_metric_delta_no_prev(self):
        import eval as eval_mod

        assert eval_mod.format_metric_delta({"tool_accuracy": 1}, None) == ""
