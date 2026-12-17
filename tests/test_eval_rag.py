"""
eval_rag.py 单元测试 —— 检索评测指标 / 分组统计 / 归档对比（不加载 embedding 模型）
"""

import json


class _StubRAG:
    """最小检索桩：evaluate_case 只依赖 retrieve(query, top_k)。"""

    def __init__(self, results):
        self._results = results

    def retrieve(self, query, top_k=3):
        return self._results[:top_k]


def _case(cid):
    from rag_eval_dataset import CASES

    return next(c for c in CASES if c["id"] == cid)


class TestDatasetShape:
    def test_total_and_groups(self):
        from collections import Counter

        from rag_eval_dataset import CASES

        assert len(CASES) == 150
        cats = Counter(c["category"] for c in CASES)
        assert cats == {"fraud_price": 90, "general_docs": 40, "negative": 20}
        subs = Counter(c["subcategory"] for c in CASES)
        assert subs["direct"] == 30 and subs["paraphrase"] == 30 and subs["attribute"] == 30
        assert subs["domain_out"] == 10 and subs["hard_negative"] == 10
        assert len({c["id"] for c in CASES}) == 150


class TestEvaluateCase:
    def test_hit_requires_source_and_all_keywords(self):
        from eval_rag import evaluate_case

        case = _case("fp_d01")
        result_text = "[来源：data/market_prices.txt] (相关度：0.1)\niPhone 14 128GB 3500-4200"
        row = evaluate_case(_StubRAG([result_text]), case, top_k=3)
        assert row["hit"] is True
        assert row["hit_at_1"] is True
        assert row["hit_at_3"] is True
        assert row["hit_at_5"] is True
        assert row["kw_recall"] == 1.0
        assert row["mrr"] == 1.0
        assert row["subcategory"] == "direct"

    def test_miss_and_partial_keyword_recall(self):
        from eval_rag import evaluate_case

        case = _case("fp_d01")
        wrong_source = "[来源：README.md] (相关度：0.1)\niPhone 14 128GB 3500-4200"
        row = evaluate_case(_StubRAG([wrong_source]), case, top_k=3)
        assert row["hit"] is False
        assert row["mrr"] == 0.0

        partial = "[来源：data/market_prices.txt] (相关度：0.1)\niPhone 14 128GB"
        row = evaluate_case(_StubRAG([partial]), case, top_k=3)
        assert row["hit"] is False
        assert 0 < row["kw_recall"] < 1.0
        assert row["mrr"] > 0

    def test_mrr_uses_first_relevant_rank(self):
        from eval_rag import evaluate_case

        case = _case("fp_d01")
        unrelated = "[来源：README.md] (相关度：0.1)\n完全无关内容"
        relevant = "[来源：data/market_prices.txt] (相关度：0.2)\niPhone 14 128GB 3500 4200"
        row = evaluate_case(_StubRAG([unrelated, relevant]), case, top_k=3)
        assert row["hit"] is True
        assert row["hit_at_1"] is False
        assert row["hit_at_3"] is True
        assert abs(row["mrr"] - 0.5) < 1e-9

    def test_hit_at_cutoffs_differ(self):
        from eval_rag import evaluate_case

        case = _case("fp_d01")
        unrelated = "[来源：README.md] (相关度：0.1)\n无关"
        relevant = "[来源：data/market_prices.txt] (相关度：0.2)\niPhone 14 128GB 3500 4200"
        row = evaluate_case(_StubRAG([unrelated, unrelated, unrelated, relevant]), case, top_k=3)
        assert row["hit_at_1"] is False
        assert row["hit_at_3"] is False
        assert row["hit_at_5"] is True
        assert row["hit"] is False  # hit 是 top_k（默认 3）口径

    def test_negative_case_expects_empty(self):
        from eval_rag import evaluate_case

        case = _case("neg_d02")
        ok = evaluate_case(_StubRAG([]), case, top_k=3)
        assert ok["hit"] is True
        assert ok["subcategory"] == "domain_out"
        false_positive = evaluate_case(
            _StubRAG(["[来源：README.md] (相关度：0.1)\n误召回"]), case, top_k=3
        )
        assert false_positive["hit"] is False


class TestComputeMetrics:
    def _rows(self):
        return [
            {
                "category": "fraud_price",
                "subcategory": "direct",
                "expect_empty": False,
                "hit": True,
                "kw_recall": 1.0,
                "mrr": 1.0,
                "elapsed": 0.01,
            },
            {
                "category": "fraud_price",
                "subcategory": "paraphrase",
                "expect_empty": False,
                "hit": False,
                "kw_recall": 0.5,
                "mrr": 0.5,
                "elapsed": 0.03,
            },
            {
                "category": "general_docs",
                "subcategory": "docs",
                "expect_empty": False,
                "hit": True,
                "kw_recall": 1.0,
                "mrr": 0.8,
                "elapsed": 0.02,
            },
            {
                "category": "negative",
                "subcategory": "domain_out",
                "expect_empty": True,
                "hit": True,
                "kw_recall": 1.0,
                "mrr": 1.0,
                "elapsed": 0.01,
            },
            {
                "category": "negative",
                "subcategory": "hard_negative",
                "expect_empty": True,
                "hit": False,
                "kw_recall": 0.0,
                "mrr": 0.0,
                "elapsed": 0.03,
            },
        ]

    def test_groups_are_separate(self):
        """防骗比价 / 通用文档 / 反例 三组指标互不混算"""
        from eval_rag import compute_retrieval_metrics

        m = compute_retrieval_metrics(self._rows())
        assert m["total"] == 5
        # 防骗组只看 fraud_price
        assert m["fraud_price"]["count"] == 2
        assert m["fraud_price"]["hit_rate"] == 0.5
        assert m["fraud_price"]["keyword_recall"] == 0.75
        assert m["fraud_price"]["mrr"] == 0.75
        # 通用文档组独立
        assert m["general_docs"]["count"] == 1
        assert m["general_docs"]["hit_rate"] == 1.0
        assert m["general_docs"]["mrr"] == 0.8
        # 反例组拆分域外/难负例
        assert m["negative"]["count"] == 2
        assert m["negative"]["no_result_accuracy"] == 0.5
        assert m["negative"]["domain_out_accuracy"] == 1.0
        assert m["negative"]["hard_negative_accuracy"] == 0.0
        # 子类别细分
        assert m["by_subcategory"]["direct"]["hit_rate"] == 1.0
        assert m["by_subcategory"]["paraphrase"]["hit_rate"] == 0.0
        assert abs(m["avg_time_ms"] - 20.0) < 1e-6

    def test_empty_rows_returns_empty(self):
        from eval_rag import compute_retrieval_metrics

        assert compute_retrieval_metrics([]) == {}

    def test_percentile_latency_ms(self):
        from eval_rag import _percentile_ms

        values = [0.01, 0.02, 0.03]
        assert abs(_percentile_ms(values, 50) - 20.0) < 1e-9
        assert abs(_percentile_ms(values, 95) - 29.0) < 1e-9
        assert _percentile_ms([], 50) == 0.0

    def test_repeat_runs_and_p50_p95(self):
        from eval_rag import compute_retrieval_metrics

        row = {
            "category": "fraud_price",
            "subcategory": "direct",
            "expect_empty": False,
            "hit": True,
            "hit_at_1": True,
            "hit_at_3": True,
            "hit_at_5": True,
            "kw_recall": 1.0,
            "mrr": 1.0,
            "elapsed": 0.02,
            "elapsed_runs": [0.01, 0.02, 0.03],
        }
        m = compute_retrieval_metrics([row])
        assert abs(m["avg_time_ms"] - 20.0) < 1e-6
        assert abs(m["p50_time_ms"] - 20.0) < 1e-6
        assert abs(m["p95_time_ms"] - 29.0) < 1e-6


class TestArchiveAndDelta:
    def _metrics(self, hit_rate=0.9, mrr=0.7, avg_ms=12.5):
        return {
            "total": 150,
            "avg_time_ms": avg_ms,
            "p50_time_ms": avg_ms,
            "p95_time_ms": avg_ms + 5,
            "fraud_price": {
                "count": 90,
                "hit_rate": hit_rate,
                "hit_at_1": hit_rate,
                "hit_at_3": hit_rate,
                "hit_at_5": hit_rate,
                "keyword_recall": 0.9,
                "mrr": mrr,
            },
            "general_docs": {
                "count": 40,
                "hit_rate": 0.8,
                "hit_at_1": 0.7,
                "hit_at_3": 0.8,
                "hit_at_5": 0.85,
                "keyword_recall": 0.8,
                "mrr": 0.7,
            },
            "negative": {
                "count": 20,
                "no_result_accuracy": 0.5,
                "domain_out_accuracy": 1.0,
                "hard_negative_accuracy": 0.0,
            },
        }

    def test_save_find_and_delta(self, tmp_path, monkeypatch):
        import eval_rag

        monkeypatch.setattr(eval_rag, "ARCHIVE_DIR", tmp_path)
        metrics = self._metrics()
        assert eval_rag.find_latest_report("vector", 3) is None

        path = eval_rag.save_report([], metrics, "vector", 3)
        assert path.endswith(".json")
        assert (tmp_path / "index.jsonl").exists()

        prev = eval_rag.find_latest_report("vector", 3)
        assert prev is not None
        assert prev["metrics"]["fraud_price"]["hit_rate"] == 0.9
        assert eval_rag.find_latest_report("hybrid", 3) is None
        assert eval_rag.find_latest_report("vector", 5) is None

        index_rec = json.loads((tmp_path / "index.jsonl").read_text(encoding="utf-8"))
        assert index_rec["retriever"] == "vector"
        assert index_rec["fraud_hit_rate"] == 0.9
        assert index_rec["fraud_hit_at_1"] == 0.9
        assert index_rec["docs_hit_at_5"] == 0.85
        assert index_rec["p95_time_ms"] == 17.5
        assert index_rec["domain_out_accuracy"] == 1.0

        delta = eval_rag.format_metric_delta(self._metrics(hit_rate=1.0, avg_ms=10.0), prev)
        assert "防骗 Hit@3" in delta and "+10.0pt" in delta
        assert "通用文档 Hit@5" in delta
        assert "P95 耗时" in delta
        assert "-2.50ms" in delta
        assert "难负例准确率" in delta
