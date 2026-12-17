"""
eval_rag.py 单元测试 —— 检索评测指标 / 归档对比（不加载 embedding 模型）
"""

import json


class _StubRAG:
    """最小检索桩：evaluate_case 只依赖 retrieve(query, top_k)。"""

    def __init__(self, results):
        self._results = results

    def retrieve(self, query, top_k=3):
        return self._results[:top_k]


class TestEvaluateCase:
    def test_hit_requires_source_and_all_keywords(self):
        from eval_rag import evaluate_case
        from rag_eval_dataset import CASES

        case = next(c for c in CASES if c["id"] == "price_001")
        result_text = "[来源：data/market_prices.txt] (相关度：0.1)\niPhone 14 128GB 3500-4200"
        row = evaluate_case(_StubRAG([result_text]), case, top_k=3)
        assert row["hit"] is True
        assert row["kw_recall"] == 1.0
        assert row["mrr"] == 1.0

    def test_miss_and_partial_keyword_recall(self):
        from eval_rag import evaluate_case
        from rag_eval_dataset import CASES

        case = next(c for c in CASES if c["id"] == "price_001")
        # 来源不对：即使关键词全中也不算 hit
        wrong_source = "[来源：README.md] (相关度：0.1)\niPhone 14 128GB 3500-4200"
        row = evaluate_case(_StubRAG([wrong_source]), case, top_k=3)
        assert row["hit"] is False
        assert row["mrr"] == 0.0

        # 来源对但缺关键词：kw_recall 部分得分
        partial = "[来源：data/market_prices.txt] (相关度：0.1)\niPhone 14 128GB"
        row = evaluate_case(_StubRAG([partial]), case, top_k=3)
        assert row["hit"] is False
        assert 0 < row["kw_recall"] < 1.0
        assert row["mrr"] > 0  # 第一条含任意关键词即算相关

    def test_mrr_uses_first_relevant_rank(self):
        from eval_rag import evaluate_case
        from rag_eval_dataset import CASES

        case = next(c for c in CASES if c["id"] == "price_001")
        unrelated = "[来源：README.md] (相关度：0.1)\n完全无关内容"
        relevant = "[来源：data/market_prices.txt] (相关度：0.2)\niPhone 14 128GB 3500 4200"
        row = evaluate_case(_StubRAG([unrelated, relevant]), case, top_k=3)
        assert row["hit"] is True
        assert abs(row["mrr"] - 0.5) < 1e-9

    def test_negative_case_expects_empty(self):
        from eval_rag import evaluate_case
        from rag_eval_dataset import CASES

        case = next(c for c in CASES if c["id"] == "neg_002")
        ok = evaluate_case(_StubRAG([]), case, top_k=3)
        assert ok["hit"] is True
        false_positive = evaluate_case(
            _StubRAG(["[来源：README.md] (相关度：0.1)\n误召回"]), case, top_k=3
        )
        assert false_positive["hit"] is False


class TestComputeMetrics:
    def test_aggregates_positive_and_negative(self):
        from eval_rag import compute_retrieval_metrics

        rows = [
            {
                "category": "market",
                "expect_empty": False,
                "hit": True,
                "kw_recall": 1.0,
                "mrr": 1.0,
                "elapsed": 0.02,
            },
            {
                "category": "docs",
                "expect_empty": False,
                "hit": False,
                "kw_recall": 0.5,
                "mrr": 0.5,
                "elapsed": 0.04,
            },
            {
                "category": "negative",
                "expect_empty": True,
                "hit": True,
                "kw_recall": 1.0,
                "mrr": 1.0,
                "elapsed": 0.03,
            },
        ]
        metrics = compute_retrieval_metrics(rows)
        assert metrics["total"] == 3
        assert metrics["positive_cases"] == 2
        assert metrics["negative_cases"] == 1
        assert metrics["hit_rate"] == 0.5
        assert metrics["keyword_recall"] == 0.75
        assert metrics["mrr"] == 0.75
        assert metrics["no_result_accuracy"] == 1.0
        assert abs(metrics["avg_time_ms"] - 30.0) < 1e-6
        assert metrics["by_category"]["market"]["hit_rate"] == 1.0

    def test_empty_rows_returns_empty(self):
        from eval_rag import compute_retrieval_metrics

        assert compute_retrieval_metrics([]) == {}


class TestArchiveAndDelta:
    def test_save_find_and_delta(self, tmp_path, monkeypatch):
        import eval_rag

        monkeypatch.setattr(eval_rag, "ARCHIVE_DIR", tmp_path)
        metrics = {
            "hit_rate": 0.9,
            "keyword_recall": 0.8,
            "mrr": 0.7,
            "no_result_accuracy": 1.0,
            "avg_time_ms": 12.5,
        }
        assert eval_rag.find_latest_report("vector", 3) is None

        path = eval_rag.save_report([], metrics, "vector", 3)
        assert path.endswith(".json")
        assert (tmp_path / "index.jsonl").exists()

        prev = eval_rag.find_latest_report("vector", 3)
        assert prev is not None
        assert prev["metrics"]["hit_rate"] == 0.9
        # 其它策略/top_k 互不干扰
        assert eval_rag.find_latest_report("hybrid", 3) is None
        assert eval_rag.find_latest_report("vector", 5) is None

        delta = eval_rag.format_metric_delta(
            {
                "hit_rate": 1.0,
                "keyword_recall": 0.75,
                "mrr": 0.9,
                "no_result_accuracy": 1.0,
                "avg_time_ms": 10.0,
            },
            prev,
        )
        assert "+10.0pt" in delta
        assert "-2.50ms" in delta
        assert (
            json.loads((tmp_path / "index.jsonl").read_text(encoding="utf-8"))["retriever"]
            == "vector"
        )
