"""
Day 52：MCP 协议适配层 —— Model Context Protocol Server
=========================================================
MCP（Model Context Protocol）是 Anthropic 推出的开放协议，用于标准化 AI 模型与工具的交互。
类似 LSP（Language Server Protocol）之于 IDE，MCP 之于 AI Agent。

本模块实现 MCP Server 端：
  - 将现有 6 个工具自动转换为 MCP 格式
  - 支持 JSON-RPC 2.0 协议（tools/list + tools/call）
  - 通过 stdio 传输（stdin 读取请求，stdout 返回响应，stderr 记录日志）

核心设计决策：
  - 零侵入：不修改 agent.py / tools.py / server.py，纯适配层
  - 工具注册表复用：从 tools._schemas 自动生成 MCP inputSchema
  - 错误隔离：工具执行异常不炸整个 MCP Server

用法：
  作为 MCP 客户端（如 Claude Desktop）的子进程启动：
    python mcp_server.py

  MCP 客户端配置示例（claude_desktop_config.json）：
    {
      "mcpServers": {
        "agentflow": {
          "command": "python",
          "args": ["mcp_server.py"],
          "cwd": "/path/to/myagent"
        }
      }
    }

参考：
  - MCP 规范：https://modelcontextprotocol.io/
  - JSON-RPC 2.0：https://www.jsonrpc.org/specification
"""

import json
import sys
import traceback
from typing import Any

from logger import get_logger
from tools import _schemas, _tools, execute

logger = get_logger(__name__)


# ============================================================
# Schema 转换：OpenAI Function Calling → MCP inputSchema
# ============================================================


def oai_to_mcp_schema(oai_schema: dict) -> dict:
    """将 OpenAI Function Calling 格式转换为 MCP Tool 格式。

    OpenAI 格式：
      {
        "type": "function",
        "function": {
          "name": "calculate",
          "description": "计算数学表达式",
          "parameters": {
            "type": "object",
            "properties": {
              "expression": {"type": "string", "description": "如 '35*9/5+32'"}
            },
            "required": ["expression"]
          }
        }
      }

    MCP 格式：
      {
        "name": "calculate",
        "description": "计算数学表达式",
        "inputSchema": {
          "type": "object",
          "properties": {
            "expression": {"type": "string", "description": "如 '35*9/5+32'"}
          },
          "required": ["expression"]
        }
      }
    """
    func = oai_schema["function"]
    return {
        "name": func["name"],
        "description": func["description"],
        "inputSchema": func["parameters"],
    }


def get_mcp_tools() -> list[dict]:
    """获取所有工具，转换为 MCP 格式"""
    return [oai_to_mcp_schema(s) for s in _schemas]


# ============================================================
# JSON-RPC 2.0 消息处理
# ============================================================


def make_response(request_id: Any, result: Any) -> dict:
    """构造 JSON-RPC 2.0 成功响应"""
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def make_error(request_id: Any, code: int, message: str) -> dict:
    """构造 JSON-RPC 2.0 错误响应"""
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


# MCP 协议版本（客户端 initialize 时未指定/非字符串时回退到该值）
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "agentflow", "version": "1.0.0"}


def handle_request(request: Any) -> dict:
    """处理单个 JSON-RPC 请求，返回响应。

    支持的方法：
      initialize               → 握手（协议版本 + tools 能力 + serverInfo）
      notifications/initialized→ 握手确认通知
      ping                     → 存活探测
      tools/list               → 返回所有工具的 MCP 描述
      tools/call               → 调用指定工具并返回结果
    """
    if not isinstance(request, dict):
        return make_error(None, -32600, "请求必须是 JSON 对象")

    request_id = request.get("id")
    if request.get("jsonrpc") != "2.0":
        return make_error(request_id, -32600, 'jsonrpc 必须为 "2.0"')

    method = request.get("method", "")
    if not isinstance(method, str) or not method:
        return make_error(request_id, -32600, "缺少 method 字段")

    params = request.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return make_error(request_id, -32602, "params 必须是对象")

    # ---- 握手 / 通知 / 存活探测 ----
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = (
            requested if isinstance(requested, str) and requested else DEFAULT_PROTOCOL_VERSION
        )
        logger.info("MCP initialize：客户端协议版本 %s", version)
        return make_response(
            request_id,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": dict(SERVER_INFO),
            },
        )

    if method == "notifications/initialized":
        # JSON-RPC 通知：通常无 id，run_stdio 不会回写；直接给个空响应方便单元测试
        return make_response(request_id, {})

    if method == "ping":
        return make_response(request_id, {})

    # ---- tools/list ----
    if method == "tools/list":
        tools = get_mcp_tools()
        logger.info("MCP tools/list：返回 %d 个工具", len(tools))
        return make_response(request_id, {"tools": tools})

    # ---- tools/call ----
    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}

        if not isinstance(tool_name, str) or not tool_name:
            return make_error(request_id, -32602, "缺少工具名称")
        if not isinstance(arguments, dict):
            return make_error(request_id, -32602, "arguments 必须是对象")

        if tool_name not in _tools:
            known = list(_tools.keys())
            logger.warning("MCP tools/call：未知工具 '%s'，已知：%s", tool_name, known)
            return make_error(request_id, -32602, f"未知工具 '{tool_name}'。可用工具：{known}")

        logger.info(
            "MCP tools/call：%s(%s)", tool_name, json.dumps(arguments, ensure_ascii=False)[:200]
        )

        try:
            result = execute(tool_name, **arguments)
            # 确保结果是字符串（MCP 约定工具调用返回 text）
            result_str = str(result)
            return make_response(request_id, {"content": [{"type": "text", "text": result_str}]})
        except Exception as e:
            logger.error("MCP tools/call 异常：%s\n%s", e, traceback.format_exc())
            return make_error(request_id, -32000, f"工具执行失败：{e}")

    # ---- 未知方法 ----
    logger.warning("MCP 收到未知方法：%s", method)
    return make_error(
        request_id,
        -32601,
        f"未知方法 '{method}'。支持：initialize, ping, tools/list, tools/call",
    )


# ============================================================
# stdio 传输层
# ============================================================


def run_stdio():
    """stdio 传输模式：从 stdin 读 JSON-RPC，向 stdout 写响应。

    这是 MCP 标准的传输方式——客户端（如 Claude Desktop）fork 一个子进程，
    通过管道发送 JSON-RPC 请求，读取 JSON-RPC 响应。
    stderr 留出来写日志，不干扰协议流。

    JSON-RPC 消息以换行符分隔（每行一个完整 JSON 对象）。
    """
    logger.info("MCP Server 启动（stdio 模式），等待请求...")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError as e:
            logger.error("MCP 收到非法 JSON：%s", e)
            error_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"JSON 解析错误：{e}"},
            }
            sys.stdout.write(json.dumps(error_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        response = handle_request(request)

        # 通知（notification）没有 id，不需要响应；非 dict 请求按错误响应
        has_id = isinstance(request, dict) and request.get("id") is not None
        if has_id or not isinstance(request, dict):
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    logger.info("MCP Server 退出（stdin 关闭）")


# ============================================================
# 入口
# ============================================================


if __name__ == "__main__":
    # MCP Server 可以单独运行测试——手动输入 JSON-RPC 请求
    print("AgentFlow MCP Server", file=sys.stderr)
    print(f"已注册 {len(_tools)} 个工具：{list(_tools.keys())}", file=sys.stderr)
    print("输入 JSON-RPC 请求（每行一个），Ctrl+C 退出", file=sys.stderr)
    print('示例：{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}', file=sys.stderr)
    print("-" * 60, file=sys.stderr)

    try:
        run_stdio()
    except KeyboardInterrupt:
        logger.info("MCP Server 被用户中断")
    except Exception:
        logger.critical("MCP Server 致命异常：%s", traceback.format_exc())
