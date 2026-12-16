"""
tools.py 单元测试 —— 工具注册表
"""


class TestToolsRegistry:
    """注册表核心功能"""

    def test_register_adds_to_tools(self):
        """register() 后工具函数存入 _tools"""
        from tools import _schemas, _tools, register

        def dummy_tool(x):
            return f"结果:{x}"

        register("dummy", "测试工具", {"x": {"type": "string", "description": "输入"}}, dummy_tool)
        try:
            assert "dummy" in _tools
            assert _tools["dummy"] is dummy_tool
        finally:
            del _tools["dummy"]
            _schemas[:] = [s for s in _schemas if s["function"]["name"] != "dummy"]

    def test_register_adds_to_schemas(self):
        """register() 后说明书存入 _schemas"""
        from tools import _schemas, _tools, register

        def dummy_tool(x):
            return f"结果:{x}"

        register(
            "dummy2", "测试工具2", {"x": {"type": "string", "description": "输入"}}, dummy_tool
        )
        try:
            schema = next((s for s in _schemas if s["function"]["name"] == "dummy2"), None)
            assert schema is not None
            assert schema["type"] == "function"
            assert schema["function"]["description"] == "测试工具2"
            assert "x" in schema["function"]["parameters"]["properties"]
            assert "x" in schema["function"]["parameters"]["required"]
        finally:
            del _tools["dummy2"]
            _schemas[:] = [s for s in _schemas if s["function"]["name"] != "dummy2"]

    def test_get_all_schemas_returns_list(self):
        from tools import get_all_schemas

        schemas = get_all_schemas()
        assert isinstance(schemas, list)
        assert len(schemas) >= 4  # calculate, web_search, execute_code, search_docs（以后可能更多）

    def test_schema_has_required_fields(self):
        from tools import get_all_schemas

        for schema in get_all_schemas():
            assert "type" in schema
            assert schema["type"] == "function"
            assert "function" in schema
            assert "name" in schema["function"]
            assert "description" in schema["function"]
            assert "parameters" in schema["function"]


class TestToolsExecute:
    """execute() 工具执行"""

    def test_execute_known_tool(self):
        from tools import execute

        result = execute("calculate", expression="2+2")
        assert "4" in result

    def test_execute_unknown_tool(self):
        from tools import execute

        result = execute("nonexistent_tool", arg="value")
        assert "未知工具" in result

    def test_execute_blocks_unauthorized_tool(self):
        """执行层校验：allowed_tools 非空时，未授权工具被拦截"""
        from tools import execute

        result = execute("execute_code", allowed_tools=["calculate"], code="print(1)")
        assert "未授权" in result

    def test_execute_allows_authorized_tool(self):
        """授权范围内的工具正常执行"""
        from tools import execute

        result = execute("calculate", allowed_tools=["calculate"], expression="2+2")
        assert "4" in result

    def test_execute_search_docs_empty_kb(self):
        """知识库为空时 search_docs 返回提示"""
        from tools import execute

        result = execute("search_docs", query="测试")
        assert "没有找到" in result

    def test_execute_coroutine_tool_in_running_loop(self):
        """回归：在事件循环里调用协程工具（execute_code）必须能执行。

        曾因 tools.execute 里 asyncio.run() 抛
        'cannot be called from a running event loop' 而一直失败（/chat 路径）。
        """
        import asyncio

        from tools import execute

        async def _main():
            return execute("execute_code", code="print(6*7)")

        result = asyncio.run(_main())
        assert "42" in result


class TestSearchDocs:
    """search_docs 函数（依赖 RAG）"""

    def test_search_docs_no_match(self, clean_rag):
        from tools import search_docs

        result = search_docs("今天天气怎么样")
        assert "没有找到" in result

    def test_search_docs_finds_content(self, clean_rag):
        from tools import search_docs

        clean_rag.ingest("AgentFlow 是福州大学学生开发的 AI Agent 框架", "项目介绍")
        result = search_docs("AgentFlow 是谁开发的")
        assert "福州大学" in result

    def test_search_docs_semantic_match(self, clean_rag):
        from tools import search_docs

        clean_rag.ingest("AgentFlow 支持计算、搜索和代码执行功能", "功能介绍")
        result = search_docs("这个项目能做什么")
        assert len(result) > 0


class TestExecuteRetryPolicy:
    """重试策略：只有瞬时故障才重试，确定性错误立刻失败"""

    def test_non_retryable_error_not_retried(self):
        from tools import _schemas, _tools, execute, register

        calls = []

        def bad_tool(x):
            calls.append(x)
            raise ValueError("参数错误")

        register("bad_tool", "测试", {"x": {"type": "string", "description": "x"}}, bad_tool)
        try:
            result = execute("bad_tool", x="1")
            assert "执行失败" in result
            assert len(calls) == 1  # 参数错误重试也是白费
        finally:
            del _tools["bad_tool"]
            _schemas[:] = [s for s in _schemas if s["function"]["name"] != "bad_tool"]

    def test_transient_error_retried_three_times(self):
        from tools import _schemas, _tools, execute, register

        calls = []

        def flaky_tool(x):
            calls.append(x)
            raise ConnectionError("网络抖动")

        register("flaky_tool", "测试", {"x": {"type": "string", "description": "x"}}, flaky_tool)
        try:
            result = execute("flaky_tool", x="1")
            assert "重试 3 次" in result
            assert len(calls) == 3  # 瞬时故障值得再试试
        finally:
            del _tools["flaky_tool"]
            _schemas[:] = [s for s in _schemas if s["function"]["name"] != "flaky_tool"]
