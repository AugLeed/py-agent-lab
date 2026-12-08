"""第 08 章验收：MCP 协议栈 + 三原语 + Host 桥接 + stdio 往返。

测试思路：每一层单独钉一个断言，最后用一次真实子进程往返收尾。
所有 server 都在内存里，不联网、不需要 API Key。
"""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest

from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.mcp import (
    DEFAULT_TTL_MS,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    PROTOCOL_VERSION,
    McpClient,
    McpError,
    McpHost,
    McpServer,
    McpTransport,
    SimpleMcpServer,
    StdioMcpTransport,
    build_code_api_index,
    build_notes_server,
    build_weather_server,
    jsonrpc_error,
    jsonrpc_request,
    jsonrpc_result,
    render_code_api_stub,
    serve_stdio,
)
from agentlab.kernel.model import ChatModel
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall


def _client(server: SimpleMcpServer, **kwargs: Any) -> McpClient:
    """造一个直连内存 server 的 client（测试夹具的轻量替代）。"""
    from agentlab.kernel.mcp import InProcessMcpTransport

    return McpClient("weather", InProcessMcpTransport(server), **kwargs)


class CountingTransport:
    """记录每次 send 的传输桩：用来验证 tools/list 缓存是否真的生效。"""

    def __init__(self, server: SimpleMcpServer) -> None:
        self.server = server
        self.requests: list[dict[str, Any]] = []

    def send(self, request: dict[str, Any]) -> dict[str, Any] | None:
        self.requests.append(request)
        return self.server.handle(request)

    def close(self) -> None:
        return None


class WrongIdTransport:
    """故意把响应 id 改错：验证 client 能把"对不上的响应"拦下来。"""

    def __init__(self, server: SimpleMcpServer) -> None:
        self.server = server

    def send(self, request: dict[str, Any]) -> dict[str, Any] | None:
        response = self.server.handle(request)
        if response is not None:
            response["id"] = 999
        return response

    def close(self) -> None:
        return None


class OneToolModel(ChatModel):
    """只发一次 MCP 工具调用的模型桩：验证 MCP 工具真的能被 Loop 驱动。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        if messages[-1].role == "tool":
            return ChatResponse(Message("assistant", "已根据天气给出建议"))
        self.calls += 1
        return ChatResponse(
            Message(
                "assistant",
                "",
                tool_calls=[
                    ToolCall("c1", "mcp_weather_get_weather", {"city": "上海"})
                ],
            ),
            finish_reason="tool_calls",
        )


# ---- 第 1 层：JSON-RPC 信封 ----


def test_jsonrpc_envelope_helpers() -> None:
    request = jsonrpc_request("tools/list", {"cursor": "2"}, request_id=7, meta={"x": 1})
    assert request["jsonrpc"] == "2.0"
    assert request["method"] == "tools/list"
    assert request["params"] == {"cursor": "2"}
    assert request["id"] == 7
    assert request["_meta"] == {"protocolVersion": PROTOCOL_VERSION, "x": 1}

    # 通知没有 id，也不该有 params 空壳。
    notification = jsonrpc_request("notifications/tools/list_changed")
    assert "id" not in notification and "params" not in notification

    assert jsonrpc_result(7, {"ok": True}) == {
        "jsonrpc": "2.0",
        "id": 7,
        "result": {"ok": True},
    }
    error = jsonrpc_error(8, INVALID_PARAMS, "bad", {"key": "city"})
    assert error["error"] == {"code": INVALID_PARAMS, "message": "bad", "data": {"key": "city"}}


# ---- 第 2 层：server 路由与错误码 ----


def test_unknown_method_and_invalid_envelope() -> None:
    server = build_weather_server()
    assert server.handle(jsonrpc_request("no/such/method", request_id=1))["error"]["code"] == (
        METHOD_NOT_FOUND
    )
    bad = {"jsonrpc": "1.0", "method": "tools/list", "id": 2}
    assert server.handle(bad)["error"]["code"] == -32600
    assert server.handle({"jsonrpc": "2.0", "method": "tools/list"})["error"]["code"] == -32600


def test_notification_returns_none_and_bad_json_returns_parse_error() -> None:
    server = build_weather_server()
    assert server.handle(jsonrpc_request("notifications/tools/list_changed")) is None
    assert server.handle({"jsonrpc": "2.0", "method": "tools/list", "id": 3}) is not None

    from agentlab.kernel.mcp import PARSE_ERROR

    assert jsonrpc_error(-1, PARSE_ERROR, "x")["error"]["code"] == PARSE_ERROR


# ---- 第 3 层：三原语 ----


def test_tools_list_pagination_and_ttl() -> None:
    # weather server 故意 page_size=1，两页才能取完两个工具。
    client = _client(build_weather_server())
    page1 = client._result("tools/list")
    assert [t["name"] for t in page1["tools"]] == ["get_weather"]
    assert page1["nextCursor"] == "1" and page1["ttlMs"] == DEFAULT_TTL_MS

    page2 = client._result("tools/list", {"cursor": page1["nextCursor"]})
    assert [t["name"] for t in page2["tools"]] == ["search"]
    assert page2["nextCursor"] is None

    # 高层方法会自动翻完所有页。
    assert [t["name"] for t in client.list_tools()] == ["get_weather", "search"]


def test_tools_call_returns_structured_content_and_self_heals_errors() -> None:
    server = SimpleMcpServer("broken")

    def boom(args: dict[str, Any]) -> str:
        raise RuntimeError("后端连不上")

    server.add_tool("boom", "会失败的工具", {"type": "object", "properties": {}}, boom)
    client = _client(server)

    result = client.call_tool("boom", {})
    assert result["isError"] is True
    assert "后端连不上" in result["content"][0]["text"]

    with pytest.raises(McpError) as exc:
        client.call_tool("missing", {})
    assert exc.value.code == INVALID_PARAMS
    assert exc.value.data == {"available": ["boom"]}


def test_resources_and_prompts_primitives() -> None:
    client = _client(build_weather_server())
    resources = client.list_resources()
    assert resources[0]["uri"] == "resource://weather/cities"
    assert "北京" in client.read_resource(resources[0]["uri"])[0]["text"]

    prompts = client.list_prompts()
    assert prompts[0]["name"] == "weather_report"
    messages = client.get_prompt("weather_report")
    assert [m["role"] for m in messages] == ["system", "user"]

    with pytest.raises(McpError):
        client.read_resource("resource://missing")
    with pytest.raises(McpError):
        client.get_prompt("missing")


def test_elicit_uses_user_callback() -> None:
    server = build_weather_server()
    server.elicitation_handler = lambda params: {
        "action": "accept",
        "content": {"confirmed": params["message"]},
    }
    client = _client(server, on_elicitation=lambda params: {"action": "accept"})
    answer = client.elicit("确认删除所有笔记？", requested_schema={"type": "object"})
    assert answer["action"] == "accept"
    assert "确认删除" in answer["content"]["confirmed"]


# ---- 第 4 层：Client 缓存 / 通知 ----


def test_tools_list_cache_and_explicit_refresh() -> None:
    transport = CountingTransport(build_weather_server())
    client = McpClient("weather", transport)

    assert len(client.list_tools()) == 2
    assert len(client.list_tools()) == 2
    # 第二次命中缓存，没有再发请求（分页 2 次 + initialize 0 次）。
    assert len(transport.requests) == 2

    client.notify_tools_changed()
    assert transport.requests[-1].get("id") is None  # 通知没有 id

    client.list_tools(refresh=True)
    # 2 次首拉 + 1 次通知 + 2 次强制翻页 = 5。
    assert len(transport.requests) == 5

    no_cache_transport = CountingTransport(build_weather_server())
    no_cache_client = McpClient("weather", no_cache_transport, cache_tools_list=False)
    no_cache_client.list_tools()
    no_cache_client.list_tools()
    assert len(no_cache_transport.requests) == 4


def test_response_id_mismatch_is_rejected() -> None:
    client = McpClient("weather", WrongIdTransport(build_weather_server()))
    with pytest.raises(McpError) as exc:
        client.initialize()
    assert exc.value.code == -32600
    assert "响应 id" in exc.value.message


def test_protocol_structural_typing() -> None:
    from agentlab.kernel.mcp import InProcessMcpTransport

    assert isinstance(InProcessMcpTransport(build_weather_server()), McpTransport)
    assert isinstance(build_weather_server(), McpServer)


# ---- 第 5 层：Host 桥接与代码执行模式 ----


def test_host_namespaces_tools_from_two_servers() -> None:
    host = McpHost()
    host.connect("weather", _client(build_weather_server()).transport)
    host.connect("notes", _client(build_notes_server()).transport)

    registry = host.tool_registry()
    # 两个 server 都有 search —— 命名空间让它们共存而不是互相覆盖。
    assert registry.names() == [
        "mcp_weather_get_weather",
        "mcp_weather_search",
        "mcp_notes_search",
    ]
    result = json.loads(registry.dispatch(ToolCall("c1", "mcp_notes_search", {"keyword": "A"})))
    assert result["source"] == "notes"

    # enabled 白名单：渐进式发现时只启用高频 server。
    host.enabled = ("weather",)
    assert host.tool_registry().names() == ["mcp_weather_get_weather", "mcp_weather_search"]


def test_host_prompt_and_resource_index() -> None:
    host = McpHost()
    host.connect("weather", _client(build_weather_server()).transport)
    assert [m["role"] for m in host.prompt_messages()] == ["system", "user"]
    assert host.resource_index() == [("weather", "resource://weather/cities")]


def test_mcp_tools_drive_existing_agent_loop() -> None:
    host = McpHost()
    host.connect("weather", _client(build_weather_server()).transport)
    events: list[str] = []
    model = OneToolModel()
    loop = AgentLoop(
        model=model,
        tools=host.tool_registry(),
        on_event=lambda event, payload: events.append(event),
    )
    answer = loop.run("上海天气怎么样？")
    assert model.calls == 1
    assert "tool_result" in events
    assert "已根据天气给出建议" in answer


def test_code_api_index_is_just_in_time_signatures() -> None:
    host = McpHost()
    host.connect("weather", _client(build_weather_server()).transport)
    index = build_code_api_index(host)
    assert "servers/weather/get_weather.py" in index
    assert "city: str" in index["servers/weather/get_weather.py"]
    assert "...\n" in index["servers/weather/get_weather.py"]

    stub = render_code_api_stub(
        "search",
        {
            "description": "搜索",
            "inputSchema": {
                "type": "object",
                "properties": {"keyword": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["keyword"],
            },
        },
    )
    assert "def search(keyword: str, limit: int | None = None)" in stub


# ---- 第 6 层：真实 stdio 往返 ----


def test_stdio_transport_real_subprocess_roundtrip() -> None:
    transport = StdioMcpTransport([sys.executable, "-m", "agentlab.kernel.mcp"])
    client = McpClient("weather", transport)
    try:
        assert client.initialize()["serverInfo"]["name"] == "weather"
        assert [t["name"] for t in client.list_tools()] == ["get_weather", "search"]
        text = client.call_tool("get_weather", {"city": "深圳"})["content"][0]["text"]
        assert json.loads(text)["city"] == "深圳"
        client.notify_tools_changed()  # 无 id 通知不会卡住等待响应
    finally:
        client.close()


def test_serve_stdio_writes_only_json_lines(capsys: pytest.CaptureFixture[str]) -> None:
    """stdio 的 stdout 是协议通道：只能写 JSON 行，调试日志必须走 stderr。"""
    from io import StringIO

    line = json.dumps(jsonrpc_request("server/discover", request_id=1)) + "\n"
    stdin = StringIO(line)
    original_stdin, original_stdout = sys.stdin, sys.stdout
    sys.stdin = stdin  # type: ignore[assignment]
    sys.stdout = StringIO()  # type: ignore[assignment]
    try:
        serve_stdio(build_weather_server())
        output = sys.stdout.getvalue()
    finally:
        sys.stdin, sys.stdout = original_stdin, original_stdout

    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert capsys.readouterr().out == ""
