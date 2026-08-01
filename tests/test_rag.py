"""
rag.py 单元测试 —— FAISS 向量 RAG

注意：ingest() 只保留 len(para) > 30 的段落，测试文本需要足够长。
"""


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
