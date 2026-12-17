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


class TestStopwordsAndCoordination:
    """停用词 + 协调性校验：域外问题不能靠一个常见词硬凑命中"""

    def test_stopwords_filtered_from_tokens(self):
        from bm25 import tokenize

        tokens = tokenize("量子力学是什么")
        assert "什么" not in tokens
        assert "是什" not in tokens
        assert "力学" in tokens

    def test_domain_out_queries_return_empty(self):
        from bm25 import BM25Index

        docs = [
            "评测集构成说明：新增特性推荐用于混合检索场景，命名字段清晰。",
            "商品：MacBook Air M2 二手\n备注：新模具外观好看但比 M1 贵一截。",
        ]
        idx = BM25Index(docs)
        # "推荐"是停用词；"好看"只剩单个非英文词命中 → 协调性校验丢弃
        assert idx.search("推荐一部好看的电影") == []
        assert idx.search("量子力学是什么") == []

    def test_short_query_single_match_allowed(self):
        from bm25 import BM25Index

        idx = BM25Index(["端口配置说明：默认监听 9000 端口"])
        # 查询只有 1 个有效词，单命中放行
        assert idx.search("端口")

    def test_ascii_single_match_allowed(self):
        from bm25 import BM25Index

        idx = BM25Index(["AgentFlow 是福州大学学生开发的通用 AI Agent 框架"])
        # 查询多个词但命中英文型号/产品名，单命中可信
        hits = idx.search("AgentFlow 的技术栈有哪些")
        assert hits
        assert hits[0][0] == 0
