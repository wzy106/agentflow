"""
bm25.py 单元测试 —— 轻量 BM25 关键词检索
"""


class TestTokenize:
    def test_chinese_bigrams(self):
        from bm25 import tokenize

        assert tokenize("二手市场均价") == ["二手", "手市", "市场", "场均", "均价"]

    def test_english_and_digits_kept_whole(self):
        from bm25 import tokenize

        assert tokenize("RTX 4060 12GB") == ["rtx", "4060", "12gb"]

    def test_mixed_text(self):
        from bm25 import tokenize

        tokens = tokenize("iPhone 14 128GB 二手")
        assert "iphone" in tokens and "14" in tokens and "128gb" in tokens
        assert "二手" in tokens

    def test_empty_text(self):
        from bm25 import tokenize

        assert tokenize("") == []
        assert tokenize(None) == []


class TestBM25Index:
    def test_ranks_exact_model_first(self):
        from bm25 import BM25Index

        docs = [
            "商品：iPhone 14 128GB 二手\n市场均价：3500-4200元",
            "商品：RTX 4060 显卡 二手\n市场均价：1600-2000元",
            "商品：机械键盘 二手\n市场均价：150-350元",
        ]
        idx = BM25Index(docs)
        hits = idx.search("RTX 4060 二手价格")
        assert hits
        assert hits[0][0] == 1
        assert hits[0][1] > 0

    def test_no_match_returns_empty(self):
        from bm25 import BM25Index

        idx = BM25Index(["iPhone 14 二手价格", "MacBook Air M1 二手"])
        assert idx.search("今天天气怎么样") == []

    def test_empty_corpus_and_empty_query(self):
        from bm25 import BM25Index

        assert BM25Index([]).search("任何查询") == []
        idx = BM25Index(["测试文档内容足够长"])
        assert idx.search("") == []
        assert idx.search("测试", top_k=0) == []

    def test_respects_top_k(self):
        from bm25 import BM25Index

        docs = [f"文档{i} 都是关于二手相机的价格说明" for i in range(5)]
        hits = BM25Index(docs).search("二手相机价格", top_k=2)
        assert len(hits) == 2
