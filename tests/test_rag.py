"""
rag.py 单元测试 —— FAISS 向量 RAG

注意：ingest() 只保留 len(para) > 30 的段落，测试文本需要足够长。
"""

import pytest


class TestVectorRAGInit:
    """初始化"""

    def test_rag_has_model(self, clean_rag):
        assert clean_rag.model is not None

    def test_rag_dimension_matches_model(self, clean_rag):
        """维度必须与当前 embedding 模型一致（换模型后不再硬编码 384）"""
        assert clean_rag.dim == clean_rag.model.get_embedding_dimension()
        assert clean_rag.dim > 0

    def test_rag_has_index(self, clean_rag):
        assert clean_rag.index is not None

    def test_rag_initial_chunks_empty(self, clean_rag):
        assert clean_rag.chunks == []
        assert clean_rag.sources == []

    def test_rag_ntotal_zero_after_clear(self, clean_rag):
        assert clean_rag.index.ntotal == 0


class TestVectorRAGIngest:
    """ingest() 文档入库"""

    def test_ingest_single_paragraph(self, clean_rag):
        text = (
            "AgentFlow 是福州大学学生开发的 AI Agent 框架，支持计算搜索代码执行等多种工具调用功能。"
        )
        n = clean_rag.ingest(text, "测试文档")
        assert n == 1
        assert clean_rag.index.ntotal == 1
        assert len(clean_rag.chunks) == 1
        assert clean_rag.sources == ["测试文档"]

    def test_ingest_multiple_paragraphs(self, clean_rag):
        text = (
            "第一段文档内容：AgentFlow 是一个功能完善的 AI Agent 框架，支持多种工具调用和扩展。\n\n"
            "第二段文档内容：该框架支持计算、搜索和代码执行等核心功能模块的调用和管理。\n\n"
            "第三段文档内容：整个项目由福州大学计算机相关专业的学生团队合作开发完成并开源。"
        )
        n = clean_rag.ingest(text, "项目介绍")
        assert n == 3
        assert clean_rag.index.ntotal == 3

    def test_ingest_short_paragraph_skipped(self, clean_rag):
        """短于 30 字符的段落被跳过，长段落保留"""
        text = "短。\n\n这是一段足够长的文本内容用于测试入库功能的长度过滤是否正常工作。"
        n = clean_rag.ingest(text, "测试")
        assert n == 1

    def test_ingest_empty_text(self, clean_rag):
        n = clean_rag.ingest("", "空文档")
        assert n == 0

    def test_ingest_truncates_long_paragraph(self, clean_rag):
        """超过 1000 字符的段落被截断"""
        long_text = "A" * 1500
        clean_rag.ingest(long_text, "长文本")
        assert len(clean_rag.chunks[0]) <= 1000

    def test_ingest_multiple_calls_accumulate(self, clean_rag):
        clean_rag.ingest(
            "这是第一段测试文本内容，用于验证多次调用 ingest 入库的累积效果是否正常。", "doc1"
        )
        clean_rag.ingest(
            "这是第二段测试文本内容，同样需要保证足够长度以通过字符数检查入库。", "doc2"
        )
        assert clean_rag.index.ntotal == 2
        assert len(clean_rag.chunks) == 2
        assert clean_rag.sources == ["doc1", "doc2"]

    def test_ingest_rejects_when_exceeding_max_chunks(self, clean_rag):
        """单次上传多个块也不能冲破上限；拒绝时不得留下半截状态"""
        text = (
            "第一段文档内容：用于验证容量上限检查在新增多个文档块时同样生效。\n\n"
            "第二段文档内容：即使当前知识库为空，本次新增块数超过上限也要整批拒绝。\n\n"
            "第三段文档内容：拒绝后内存与 FAISS 索引应保持原样，不能只写入一部分。"
        )
        with pytest.raises(ValueError, match="容量上限"):
            clean_rag.ingest(text, "测试", max_chunks=2)
        assert clean_rag.chunks == []
        assert clean_rag.index.ntotal == 0


class TestVectorRAGRetrieve:
    """retrieve() 语义搜索"""

    def test_retrieve_empty_index(self, clean_rag):
        results = clean_rag.retrieve("什么问题")
        assert results == []

    def test_retrieve_exact_match(self, clean_rag):
        clean_rag.ingest(
            "AgentFlow 是福州大学学生开发的 AI Agent 框架，支持计算搜索代码执行。",
            "项目介绍",
        )
        results = clean_rag.retrieve("AgentFlow 是谁开发的")
        assert len(results) > 0
        assert "福州大学" in results[0]

    def test_retrieve_semantic_match(self, clean_rag):
        """语义相近但用词不同——关键词匹配搜不到但向量匹配能搜到"""
        clean_rag.ingest(
            "AgentFlow 项目由福州大学计算机专业的学生团队开发完成并开源发布。",
            "项目介绍",
        )
        results = clean_rag.retrieve("这个项目是谁制作的")
        assert len(results) > 0

    def test_retrieve_irrelevant_query_filtered(self, clean_rag):
        """不相关问题被 distance_threshold 过滤"""
        clean_rag.ingest(
            "AgentFlow 是一个功能完善的 AI Agent 开发框架，支持多种工具调用。",
            "项目介绍",
        )
        results = clean_rag.retrieve("今天天气怎么样")
        assert results == []

    def test_retrieve_returns_source_info(self, clean_rag):
        clean_rag.ingest(
            "测试文档的主要内容包括：这是一份关于 Agent 框架设计原理的技术说明文档。",
            "技术文档",
        )
        results = clean_rag.retrieve("技术文档")
        assert len(results) > 0
        assert "[来源：" in results[0]

    def test_retrieve_respects_top_k(self, clean_rag):
        """top_k 参数限制返回数量"""
        paragraphs = [
            f"第{i}段文档：这是关于 AI Agent 框架各个功能模块的详细技术说明文档资料。"
            for i in range(5)
        ]
        text = "\n\n".join(paragraphs)
        clean_rag.ingest(text, "文档")
        results = clean_rag.retrieve("Agent 框架", top_k=2)
        assert len(results) <= 2


class TestVectorRAGClear:
    """clear() 清空"""

    def test_clear_empties_chunks(self, clean_rag):
        clean_rag.ingest("测试文本内容足够长以确保能够通过长度检查正常入库并被检索到。", "测试")
        clean_rag.clear()
        assert clean_rag.chunks == []
        assert clean_rag.sources == []
        assert clean_rag.index.ntotal == 0

    def test_clear_idempotent(self, clean_rag):
        clean_rag.clear()
        clean_rag.clear()
        assert clean_rag.index.ntotal == 0

    def test_clear_then_ingest_works(self, clean_rag):
        clean_rag.ingest(
            "第一次入库的测试文本内容，需要确保字符长度足够通过 ingest 的三十字符检查。",
            "doc1",
        )
        clean_rag.clear()
        clean_rag.ingest(
            "第二次入库的全新测试文本内容，同样需要保证足够长度以通过字符数检查入库。",
            "doc2",
        )
        assert clean_rag.index.ntotal == 1
        assert "第二次" in clean_rag.chunks[0]


class TestVectorRAGPersistence:
    """持久化：元数据用 JSON（替代 pickle），并兼容旧版 pickle 迁移"""

    def test_save_writes_json_metadata(self, clean_rag):
        import json
        import os

        from rag import rag

        rag.ingest("AgentFlow 是福州大学学生开发的 AI Agent 框架，支持多种工具调用功能。", "测试")
        meta_path = os.path.join(rag.data_dir, "meta.json")
        assert os.path.exists(meta_path)
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        assert "chunks" in meta and "sources" in meta
        assert len(meta["chunks"]) == len(meta["sources"]) > 0

    def test_no_pickle_written(self, clean_rag):
        """新数据不再生成 meta.pkl（消除 pickle 反序列化 RCE 面）"""
        import os

        from rag import rag

        rag.ingest("AgentFlow 支持计算搜索和代码执行三大核心功能模块供用户使用。", "测试")
        assert not os.path.exists(os.path.join(rag.data_dir, "meta.pkl"))

    def test_load_migrates_legacy_pickle(self, tmp_path):
        """旧版 meta.pkl 存在时自动迁移为 meta.json（回归：不再依赖 pickle 加载）"""
        import os
        import pickle

        from config import config
        from rag import VectorRAG

        # 1. 用真实实例写入一份旧格式数据（手工制造 meta.pkl + 已有 faiss.index）
        old = VectorRAG(model_name=config.embedding_model, data_dir=str(tmp_path))
        old.ingest("AgentFlow 是福州大学学生开发的 AI Agent 框架，支持多种工具调用。", "旧文档")
        with open(os.path.join(str(tmp_path), "meta.pkl"), "wb") as f:
            pickle.dump({"chunks": old.chunks, "sources": old.sources}, f)
        os.remove(os.path.join(str(tmp_path), "meta.json"))

        # 2. 新实例加载 → 应自动迁移成 JSON，并删除旧 pickle
        fresh = VectorRAG(model_name=config.embedding_model, data_dir=str(tmp_path))
        # 惰性加载：构造不触发生成，首次使用（这里手动触发）才 _load → 迁移
        fresh._ensure_loaded()
        assert fresh.chunks == old.chunks
        assert os.path.exists(os.path.join(str(tmp_path), "meta.json"))
        assert not os.path.exists(os.path.join(str(tmp_path), "meta.pkl"))


class TestRetrieverStrategies:
    """检索策略接口：默认 vector / 可切换 bm25 / hybrid（向量 + BM25 RRF）"""

    def test_default_retriever_is_vector(self, clean_rag):
        assert clean_rag.retriever.name == "vector"

    def test_unknown_retriever_falls_back_to_vector(self):
        from rag import make_retriever

        assert make_retriever("no-such-mode").name == "vector"
        assert make_retriever("faiss").name == "vector"

    def test_bm25_finds_exact_model(self, clean_rag):
        try:
            clean_rag.set_retriever("bm25")
            clean_rag.ingest(
                "商品：iPhone 14 128GB 二手\n市场均价：3500-4200元\n备注：成色影响价格",
                "market",
            )
            clean_rag.ingest(
                "商品：RTX 4060 显卡 二手\n市场均价：1600-2000元\n备注：注意检查矿卡",
                "market",
            )
            results = clean_rag.retrieve("RTX 4060 二手价格", top_k=2)
            assert results
            assert "RTX 4060" in results[0]
            assert "[来源：market]" in results[0]
            assert "BM25相关度" in results[0]
        finally:
            clean_rag.set_retriever("vector")

    def test_hybrid_fuses_vector_and_bm25(self, clean_rag):
        try:
            clean_rag.set_retriever("hybrid")
            clean_rag.ingest(
                "商品：iPhone 14 128GB 二手\n市场均价：3500-4200元\n备注：成色影响价格",
                "market",
            )
            clean_rag.ingest(
                "商品：RTX 4060 显卡 二手\n市场均价：1600-2000元\n备注：注意检查矿卡",
                "market",
            )
            results = clean_rag.retrieve("RTX 4060 二手价格", top_k=2)
            assert results
            assert "RTX 4060" in results[0]
            assert "混合相关度" in results[0]
            assert len(results) <= 2
        finally:
            clean_rag.set_retriever("vector")

    def test_hybrid_empty_index_returns_empty(self, clean_rag):
        try:
            clean_rag.set_retriever("hybrid")
            assert clean_rag.retrieve("任意查询") == []
        finally:
            clean_rag.set_retriever("vector")

    def test_hybrid_rebuilds_bm25_after_new_ingest(self, clean_rag):
        try:
            clean_rag.set_retriever("hybrid")
            clean_rag.ingest(
                "商品：iPhone 14 128GB 二手\n市场均价：3500-4200元\n备注：成色影响价格",
                "market",
            )
            assert clean_rag.retrieve("今天天气怎么样") == []
            clean_rag.ingest(
                "商品：RTX 4060 显卡 二手\n市场均价：1600-2000元\n备注：注意检查矿卡",
                "market",
            )
            results = clean_rag.retrieve("RTX 4060", top_k=2)
            assert results and "RTX 4060" in results[0]
        finally:
            clean_rag.set_retriever("vector")

    def test_cache_key_includes_retriever_mode(self, clean_rag):
        try:
            vector_key = clean_rag._cache_key("同一查询", 3, 1.1)
            clean_rag.set_retriever("hybrid")
            hybrid_key = clean_rag._cache_key("同一查询", 3, 1.1)
            assert vector_key != hybrid_key
            assert ":vector:" in vector_key and ":hybrid:" in hybrid_key
        finally:
            clean_rag.set_retriever("vector")


class TestAnswerabilityGate:
    """答案可达性校验：库里没有的型号不能被硬凑召回"""

    IPHONE14 = (
        "商品：iPhone 14 128GB 二手\n"
        "市场均价：3500-4200元\n"
        "成色影响：9成新接近上限，7成新接近下限\n"
        "备注：2022年发布，二手市场流通量大，价格稳定"
    )

    def test_digit_identifier_mismatch_rejected(self):
        from rag import chunk_supports_identifiers

        assert chunk_supports_identifiers("iPhone 16 128GB 二手价格", self.IPHONE14) is False
        assert chunk_supports_identifiers("RTX 5090 显卡二手价格", self.IPHONE14) is False

    def test_matching_model_and_alias_accepted(self):
        from rag import chunk_supports_identifiers

        assert chunk_supports_identifiers("iPhone 14 128GB 二手市场价", self.IPHONE14) is True
        # 口语别名：128G 匹配 128GB，14 匹配 iPhone 14
        assert chunk_supports_identifiers("苹果14 128G 二手能卖多少", self.IPHONE14) is True
        # 容量前缀：50L 匹配 50-100L 区间写法
        assert chunk_supports_identifiers("50L小冰箱二手多少钱", "小冰箱（50-100L）二手") is True
        # 连写：Mini3 匹配 Mini 3
        assert (
            chunk_supports_identifiers("大疆Mini3 Pro无人机", "DJI Mini 3 Pro 无人机 二手") is True
        )

    def test_english_model_word_required(self):
        from rag import chunk_supports_identifiers

        ps5 = "商品：PS5 光驱版 二手\n市场均价：2200-2800元"
        assert chunk_supports_identifiers("PS5 Slim 二手均价", ps5) is False
        assert chunk_supports_identifiers("PS5 光驱版二手价格", ps5) is True

    def test_price_and_condition_numbers_are_noise(self):
        from rag import chunk_supports_identifiers

        listing = (
            "iPhone 14 128GB 9成新，电池健康92%，箱说齐全，"
            "无拆无修，走闲鱼平台交易，价格3800元。"
        )
        assert chunk_supports_identifiers(listing, self.IPHONE14) is True

    def test_pure_chinese_query_not_gated(self):
        from rag import chunk_supports_identifiers

        assert chunk_supports_identifiers("今天天气怎么样", self.IPHONE14) is True

    def test_condition_words_after_model_number_are_not_noise(self):
        """型号后面紧跟 成色/新机 时不能把型号数字当噪声剥掉"""
        from rag import chunk_supports_identifiers

        assert chunk_supports_identifiers("iPhone 16 成色极佳的二手价格", self.IPHONE14) is False
        assert chunk_supports_identifiers("iPhone 16 新机二手价格", self.IPHONE14) is False

    def test_hard_negative_returns_empty_for_all_strategies(self, clean_rag):
        clean_rag.ingest(self.IPHONE14, "market")
        clean_rag.ingest(
            "商品：iPhone 15 128GB 二手\n市场均价：4300-5000元\n备注：2023年发布，二手市场逐渐起量",
            "market",
        )
        try:
            for mode in ("vector", "bm25", "hybrid"):
                clean_rag.set_retriever(mode)
                assert clean_rag.retrieve("iPhone 16 128GB 二手价格") == [], mode
                assert clean_rag.retrieve("iPhone 14 128GB 二手价格"), mode
        finally:
            clean_rag.set_retriever("vector")

    def test_gate_can_be_disabled_by_config(self, clean_rag, monkeypatch):
        import rag as rag_mod

        clean_rag.ingest(self.IPHONE14, "market")
        clean_rag.set_retriever("vector")
        # 改 rag 模块实际持有的 config 实例（test_config reload 后模块引用可能不同）
        monkeypatch.setattr(rag_mod.config, "rag_answerability_check", False)
        assert clean_rag.retrieve("iPhone 16 128GB 二手价格")
        monkeypatch.setattr(rag_mod.config, "rag_answerability_check", True)
        assert clean_rag.retrieve("iPhone 16 128GB 二手价格") == []


class TestMarkdownChunking:
    """Markdown 感知切块：标题上下文、代码块完整、长章节保留标题"""

    def test_heading_prefix_carried_into_chunks(self):
        from rag import VectorRAG

        text = (
            "# AgentFlow\n\n"
            "## 技术栈\n\n"
            "后端使用 Python FastAPI，向量检索使用 FAISS 与中文 embedding 模型。\n\n"
            "## 安全\n\n"
            "计算器采用白名单、compile、co_names 与空 __builtins__ 四层沙箱。"
        )
        chunks = VectorRAG._split_chunks(text)
        assert any("## 技术栈" in c and "FastAPI" in c for c in chunks)
        assert any("## 安全" in c and "白名单" in c for c in chunks)
        # 标题不会串到别的章节
        assert not any("## 安全" in c and "FastAPI" in c for c in chunks)

    def test_fenced_code_block_not_split_by_inner_blank_lines(self):
        from rag import VectorRAG

        text = (
            "## 示例\n\n"
            "```python\n"
            "def main():\n"
            "    value = 'first-part'\n"
            "\n"
            "    return 'second-part'\n"
            "```\n"
        )
        chunks = VectorRAG._split_chunks(text)
        assert len(chunks) == 1
        assert "first-part" in chunks[0] and "second-part" in chunks[0]
        assert chunks[0].startswith("## 示例")

    def test_long_section_split_keeps_heading_and_size_limit(self):
        from rag import VectorRAG

        text = "## 长章节\n\n" + ("这是一段很长的说明文字，用来验证滑窗切块。" * 80)
        chunks = VectorRAG._split_chunks(text)
        assert len(chunks) > 1
        assert all(c.startswith("## 长章节") for c in chunks)
        assert all(len(c) <= VectorRAG._CHUNK_SIZE for c in chunks)

    def test_pathological_long_heading_does_not_explode_chunks(self):
        """超长标题前缀不能让可用窗口退化到 100、步长退化到 1"""
        from rag import VectorRAG

        text = "# " + ("超长标题" * 300) + "\n\n" + ("这是一段正常正文内容用于验证切块。" * 100)
        chunks = VectorRAG._split_chunks(text)
        assert 1 < len(chunks) <= 10
        assert all(len(c) <= VectorRAG._CHUNK_SIZE for c in chunks)
