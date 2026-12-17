"""
防骗规则快路径评测测试 —— 数据集完整性 / 指标计算 / 归档对比
"""


class TestFraudEvalDatasetIntegrity:
    def test_counts_and_unique_ids(self):
        from fraud_eval_dataset import CASES

        assert len(CASES) == 121
        ids = [c["id"] for c in CASES]
        assert len(ids) == len(set(ids))
        assert sum(1 for c in CASES if c["expected_level"] == "none") == 40
        assert sum(1 for c in CASES if c["expected_level"] == "high") > 0
        assert sum(1 for c in CASES if c["expected_level"] == "medium") > 0

    def test_labels_are_well_formed(self):
        from fraud_eval_dataset import ALL_RULE_NAMES, CASES, HIGH_RULES

        for case in CASES:
            assert set(case["expected_rules"]) <= ALL_RULE_NAMES, case["id"]
            if case["expected_level"] == "none":
                assert case["expected_rules"] == [], case["id"]
            else:
                assert case["expected_rules"], case["id"]
                expected_level = (
                    "high"
                    if any(rule in HIGH_RULES for rule in case["expected_rules"])
                    else "medium"
                )
                assert case["expected_level"] == expected_level, case["id"]


class TestFastPathEvaluation:
    def test_full_dataset_smoke_and_metrics(self):
        import eval_fraud

        rows, metrics = eval_fraud.runner()
        assert metrics["total"] == 121
        assert len(rows) == 121
        # 当前规则库与标注一致：无误报/漏报
        assert metrics["level_accuracy"] == 1.0
        assert metrics["risk_precision"] == 1.0
        assert metrics["risk_recall"] == 1.0
        assert metrics["rule_f1"] == 1.0
        assert metrics["normal_false_positive"] == 0
        assert metrics["avg_time_ms"] >= 0

    def test_metrics_formula_with_miss_and_false_positive(self):
        from eval_fraud import compute_metrics

        rows = [
            {
                "expected_level": "high",
                "level_match": True,
                "risk_tp": True,
                "risk_fp": False,
                "risk_tn": False,
                "risk_fn": False,
                "rule_tp": ["押金诈骗"],
                "rule_fp": [],
                "rule_fn": [],
                "elapsed": 0.002,
            },
            {
                "expected_level": "none",
                "level_match": False,
                "risk_tp": False,
                "risk_fp": True,
                "risk_tn": False,
                "risk_fn": False,
                "rule_tp": [],
                "rule_fp": ["紧迫话术"],
                "rule_fn": [],
                "elapsed": 0.004,
            },
            {
                "expected_level": "high",
                "level_match": False,
                "risk_tp": False,
                "risk_fp": False,
                "risk_tn": False,
                "risk_fn": True,
                "rule_tp": [],
                "rule_fp": [],
                "rule_fn": ["信息窃取"],
                "elapsed": 0.006,
            },
        ]
        m = compute_metrics(rows)
        assert m["total"] == 3
        assert m["risk_tp"] == 1 and m["risk_fp"] == 1 and m["risk_fn"] == 1
        assert abs(m["risk_precision"] - 0.5) < 1e-9
        assert abs(m["risk_recall"] - 0.5) < 1e-9
        assert m["normal_false_positive"] == 1
        assert abs(m["avg_time_ms"] - 4.0) < 1e-6
        assert compute_metrics([]) == {}

    def test_archive_and_delta(self, tmp_path, monkeypatch):
        import eval_fraud

        monkeypatch.setattr(eval_fraud, "ARCHIVE_DIR", tmp_path)
        assert eval_fraud.find_latest_report() is None
        _, metrics = eval_fraud.runner()
        path = eval_fraud.save_report([], metrics)
        assert path.endswith(".json")
        prev = eval_fraud.find_latest_report()
        assert prev is not None
        assert prev["metrics"]["risk_f1"] == 1.0
        delta = eval_fraud.format_metric_delta(metrics, prev)
        assert "风险 Precision" in delta
        assert "与上次归档对比" in delta
