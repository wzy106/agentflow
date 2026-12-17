"""
Day 52：MCP 协议适配层测试
"""

from mcp_server import get_mcp_tools, handle_request, oai_to_mcp_schema


class TestSchemaConversion:
    """OpenAI → MCP Schema 转换测试"""

    def test_convert_basic_tool(self):
        oai = {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "计算数学表达式",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string", "description": "算式"}},
                    "required": ["expression"],
                },
            },
        }
        mcp = oai_to_mcp_schema(oai)
        assert mcp["name"] == "calculate"
        assert mcp["description"] == "计算数学表达式"
        assert mcp["inputSchema"]["type"] == "object"
        assert "expression" in mcp["inputSchema"]["properties"]
        assert mcp["inputSchema"]["required"] == ["expression"]

    def test_no_extra_fields(self):
        """MCP schema 不应包含 OpenAI 特有的字段"""
        oai = {
            "type": "function",
            "function": {
                "name": "test",
                "description": "test tool",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        mcp = oai_to_mcp_schema(oai)
        assert "type" not in mcp  # OpenAI 的 "type": "function" 不应出现
        assert "function" not in mcp


class TestGetMcpTools:
    """工具列表获取测试"""

    def test_returns_list(self):
        tools = get_mcp_tools()
        assert isinstance(tools, list)
        assert (
            len(tools) >= 6
        )  # calculate, web_search, execute_code, search_docs, compare_price, check_fraud_risk

    def test_each_tool_has_required_fields(self):
        tools = get_mcp_tools()
        for tool in tools:
            assert "name" in tool, f"工具缺少 name：{tool}"
            assert "description" in tool, f"工具缺少 description：{tool}"
            assert "inputSchema" in tool, f"工具缺少 inputSchema：{tool}"
            assert "type" in tool["inputSchema"], f"inputSchema 缺少 type：{tool['name']}"

    def test_tool_names_are_unique(self):
        tools = get_mcp_tools()
        names = [t["name"] for t in tools]
        assert len(names) == len(set(names)), f"工具名重复：{names}"


class TestToolsList:
    """tools/list 方法测试"""

    def test_tools_list_response_structure(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            }
        )
        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 1
        assert "result" in response
        assert "tools" in response["result"]
        assert len(response["result"]["tools"]) >= 6

    def test_tools_list_with_null_id(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": None,
                "method": "tools/list",
                "params": {},
            }
        )
        assert response["jsonrpc"] == "2.0"
        assert response["id"] is None


class TestToolsCall:
    """tools/call 方法测试"""

    def test_calculate_tool(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "calculate", "arguments": {"expression": "1+1"}},
            }
        )
        assert response["jsonrpc"] == "2.0"
        assert "result" in response
        content = response["result"]["content"]
        assert len(content) == 1
        assert content[0]["type"] == "text"
        assert "2" in content[0]["text"]

    def test_fraud_check_tool(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "check_fraud_risk",
                    "arguments": {"text": "加微信 xxx123 私聊，先付款后发货"},
                },
            }
        )
        assert response["jsonrpc"] == "2.0"
        result = response["result"]["content"][0]["text"]
        assert (
            "高风险" in result or "high" in result.lower() or "可疑" in result or "诈骗" in result
        )

    def test_unknown_tool_error(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        )
        assert response["jsonrpc"] == "2.0"
        assert "error" in response
        assert response["error"]["code"] == -32602

    def test_missing_tool_name(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"arguments": {}},
            }
        )
        assert "error" in response
        assert response["error"]["code"] == -32602


class TestUnknownMethod:
    """未知方法错误处理"""

    def test_unknown_method_error(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "some/unknown/method",
                "params": {},
            }
        )
        assert response["jsonrpc"] == "2.0"
        assert "error" in response
        assert response["error"]["code"] == -32601

    def test_missing_method_error(self):
        response = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "params": {},
            }
        )
        assert "error" in response
        assert response["error"]["code"] == -32600


class TestJsonRpcCompliance:
    """JSON-RPC 2.0 合规性测试"""

    def test_all_responses_have_jsonrpc_version(self):
        """所有响应必须包含 jsonrpc: "2.0" """
        test_cases = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "calculate", "arguments": {"expression": "1+1"}},
            },
            {"jsonrpc": "2.0", "id": 3, "method": "unknown_method", "params": {}},
        ]
        for req in test_cases:
            resp = handle_request(req)
            assert resp["jsonrpc"] == "2.0", f"响应缺少 jsonrpc 版本号：{resp}"

    def test_response_id_matches_request_id(self):
        """响应 id 必须匹配请求 id"""
        test_ids = [1, "abc", None, 42]
        for req_id in test_ids:
            resp = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/list",
                    "params": {},
                }
            )
            assert resp["id"] == req_id


class TestIntegration:
    """集成测试：端到端流程"""

    def test_list_then_call_flow(self):
        """先列出工具，再调用其中一个"""
        # Step 1: 列出工具
        list_resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            }
        )
        tools = list_resp["result"]["tools"]
        assert len(tools) >= 6

        # Step 2: 找到 calculate 工具
        calc_schema = None
        for t in tools:
            if t["name"] == "calculate":
                calc_schema = t
                break
        assert calc_schema is not None
        assert "expression" in calc_schema["inputSchema"]["properties"]

        # Step 3: 调用它
        call_resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "calculate", "arguments": {"expression": "3*4"}},
            }
        )
        assert "12" in call_resp["result"]["content"][0]["text"]

    def test_all_registered_tools_listed(self):
        """所有注册的工具都应该在 tools/list 中出现"""
        from tools import _tools as registered_tools

        resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            }
        )
        listed_names = {t["name"] for t in resp["result"]["tools"]}

        for name in registered_tools:
            assert name in listed_names, f"工具 '{name}' 已注册但未在 tools/list 中出现"


class TestProtocolHandshake:
    """MCP 握手：initialize / notifications/initialized / ping"""

    def test_initialize_returns_capabilities(self):
        resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "t"}},
            }
        )
        result = resp["result"]
        assert result["protocolVersion"] == "2024-11-05"
        assert result["capabilities"]["tools"] == {"listChanged": False}
        assert result["serverInfo"]["name"] == "agentflow"

    def test_initialize_defaults_version_when_missing(self):
        from mcp_server import DEFAULT_PROTOCOL_VERSION

        resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert resp["result"]["protocolVersion"] == DEFAULT_PROTOCOL_VERSION

    def test_notifications_initialized(self):
        resp = handle_request(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
        )
        assert "error" not in resp
        assert resp["result"] == {}

    def test_ping(self):
        resp = handle_request({"jsonrpc": "2.0", "id": 9, "method": "ping", "params": {}})
        assert resp["id"] == 9
        assert resp["result"] == {}


class TestMalformedRequests:
    """畸形 JSON-RPC 输入不崩：非对象 / 错误 jsonrpc / params 非对象 / arguments 非对象"""

    def test_non_object_request(self):
        resp = handle_request(["not", "a", "dict"])
        assert resp["error"]["code"] == -32600

    def test_wrong_jsonrpc_version(self):
        resp = handle_request({"jsonrpc": "1.0", "id": 1, "method": "ping"})
        assert resp["error"]["code"] == -32600

    def test_params_not_object(self):
        resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": ["x"]})
        assert resp["error"]["code"] == -32602

    def test_arguments_not_object(self):
        resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "calculate", "arguments": ["1+1"]},
            }
        )
        assert resp["error"]["code"] == -32602
