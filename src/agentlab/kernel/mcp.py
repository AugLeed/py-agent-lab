"""第 08 章 · MCP —— 工具生态的 USB-C 标准。

MCP（Model Context Protocol）解决的是 M×N → M+N：
M 个 AI 应用接 N 个外部系统，原本要写 M×N 份胶水；统一协议后，
应用只实现一个 client，系统只实现一个 server。

本章在已有 Loop 上**增量包一层**，不重写前七章任何代码：

1. JSON-RPC 2.0 数据层：请求/响应信封、错误码、能力发现。无状态——每个请求
   在 _meta 里自带协议版本，server 可以独立处理每一个请求。
2. 传输层：InProcessMcpTransport（进程内直连，测试用）与
   StdioMcpTransport（真实子进程 + stdin/stdout 逐行 JSON，本地标准传输）。
3. 三角色：Host 管多个 Client，每个 Client 专属连一个 Server。
4. 三大原语：Tools（调用）/ Resources（读取）/ Prompts（模板），以及
   Elicitation（server 向用户要补充信息）。
5. 桥接：把 MCP 的 tools/list 结果转成第 04 章的 ToolSpec，用命名空间前缀
   注册进 ToolRegistry，AgentLoop 一个字都不用改。

时效提示（教案 8.2.3）：2026-07-28 版已弃用 Roots / Sampling / Logging。
这里只实现仍然有效的部分。

Java 类比速查：
    JSON-RPC 信封      → DTO + 统一响应包装类
    McpTransport       → interface + 两个实现（Local / Process）
    SimpleMcpServer    → Spring Controller，按 method 路由到不同 handler
    McpClient          → RestTemplate 风格的 typed client
    McpHost            → 多 client 的编排容器（≈ 聚合服务）
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agentlab.kernel.tool import ToolFn, ToolRegistry, ToolSpec, error_result

# ---- 协议常量 ----

PROTOCOL_VERSION = "2026-07-28"
JSONRPC_VERSION = "2.0"
DEFAULT_TTL_MS = 300_000  # tools/list 建议缓存 5 分钟（教案 8.2.4）

# JSON-RPC 2.0 标准错误码（≈ Java 里的枚举常量）
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class McpError(Exception):
    """MCP 协议层异常：带 JSON-RPC 错误码，便于 client 精确处理。

    参数：
        code:    JSON-RPC 错误码，如 METHOD_NOT_FOUND
        message: 人类可读原因
        data:    可选的机器可读附加信息（如可用工具名列表）
    """

    def __init__(self, code: int, message: str, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


# ---- 第 1 层：JSON-RPC 2.0 信封 ----


def jsonrpc_request(
    method: str,
    params: dict[str, Any] | None = None,
    *,
    request_id: int | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造一条 JSON-RPC 请求。

    参数：
        method:     方法名，如 "tools/list"
        params:     方法参数；None 时不写这个键（JSON-RPC 允许省略）
        request_id: 请求 id；None 表示"通知"——server 不回响应
        meta:       协议元信息，无状态协议靠它自带版本与能力

    返回：
        可直接 json.dumps 的字典

    为什么 id 是可选：通知（notifications/...）没有 id，也不该有响应。
    这是"发后不管"（fire-and-forget）的标准表达。
    """
    payload: dict[str, Any] = {
        "jsonrpc": JSONRPC_VERSION,
        "method": method,
    }
    if params is not None:
        payload["params"] = params
    if request_id is not None:
        payload["id"] = request_id
    # _meta 是无状态协议的关键：server 不需要记住"握手状态"。
    payload["_meta"] = {"protocolVersion": PROTOCOL_VERSION, **(meta or {})}
    return payload


def jsonrpc_result(request_id: int, result: dict[str, Any]) -> dict[str, Any]:
    """构造成功响应：{"jsonrpc":"2.0","id":n,"result":{...}}。"""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def jsonrpc_error(
    request_id: int, code: int, message: str, data: dict[str, Any] | None = None
) -> dict[str, Any]:
    """构造失败响应：result 换成 error 对象，绝不既有 result 又有 error。"""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}


# ---- 第 2 层：传输抽象（Java interface + 两个实现） ----


@runtime_checkable
class McpServer(Protocol):
    """server 侧协议：只有一个统一入口 handle()。

    SimpleMcpServer 不需要显式继承它——有同形状的 handle 就算实现。
    传输层只依赖这个最小接口，不依赖具体 server 实现。
    """

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """处理一条 JSON-RPC 请求，通知返回 None。"""
        ...


@runtime_checkable
class McpTransport(Protocol):
    """传输层协议：只关心"把一条 JSON-RPC 消息送出去、把响应拿回来"。

    结构化类型（鸭子类型）：InProcessMcpTransport 和 StdioMcpTransport 都没有
    继承这个类，只要有同形状的 send/close 就算实现——跟第 06 章 ContextProvider
    是同一个套路。@runtime_checkable 让 isinstance() 在运行时可用。
    """

    def send(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """发送一条请求；通知（无 id）返回 None。"""
        ...

    def close(self) -> None:
        """释放资源（子进程 / 管道）。"""
        ...


@dataclass
class InProcessMcpTransport:
    """进程内直连：client 直接调 server.handle()，零序列化、零进程。

    用途：测试和教学——先把协议逻辑跑通，再换 stdio 看真实边界。
    Java 类比：同一个 JVM 里直接调方法，而不是走 HTTP。
    """

    server: McpServer

    def send(self, request: dict[str, Any]) -> dict[str, Any] | None:
        return self.server.handle(request)

    def close(self) -> None:
        """进程内没有外部资源要关，空实现即可。"""
        return None


@dataclass
class StdioMcpTransport:
    """标准输入输出传输：启动一个 server 子进程，逐行交换 JSON。

    本地 MCP 的标准做法：stdout 是协议通道，日志只能走 stderr。
    行分隔 JSON（newline-delimited JSON）= 一条消息一行，比解析整体流简单。

    字段：
        command: 启动命令，如 [sys.executable, "-m", "agentlab.kernel.mcp"]
        env:     传给子进程的环境变量；None 时自动补上本项目的 src 路径
    """

    command: list[str]
    env: dict[str, str] | None = None
    _process: subprocess.Popen[str] | None = field(default=None, init=False, repr=False)

    def _ensure_started(self) -> subprocess.Popen[str]:
        """懒启动子进程：第一次 send 时才 fork，避免构造即起进程。"""
        if self._process is not None:
            return self._process

        env = os.environ.copy()
        if self.env is not None:
            env.update(self.env)
        else:
            # 让子进程即使从别的工作目录启动，也能 import 到 src/agentlab。
            # parents[2] 对 .../src/agentlab/kernel/mcp.py 就是 .../src。
            src = str(Path(__file__).resolve().parents[2])
            existing = env.get("PYTHONPATH", "")
            paths = [p for p in existing.split(os.pathsep) if p]
            if src not in paths:
                paths.insert(0, src)
            env["PYTHONPATH"] = os.pathsep.join(paths)

        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,  # 行缓冲：write 一行后 flush 立刻送到对端
            env=env,
        )
        return self._process

    def send(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """写一行请求、读一行响应；通知（无 id）不读响应。"""
        process = self._ensure_started()
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        process.stdin.flush()

        if "id" not in request:
            return None  # 通知：server 不回，client 也不等

        line = process.stdout.readline()
        if not line:
            raise McpError(INTERNAL_ERROR, "MCP server 关闭了 stdout（进程可能已退出）")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise McpError(PARSE_ERROR, f"MCP 响应不是合法 JSON：{line[:80]!r}") from exc
        if not isinstance(response, dict):
            raise McpError(INVALID_REQUEST, "MCP 响应必须是 JSON 对象")
        return response

    def close(self) -> None:
        """先关 stdin 让 server 读到 EOF 自行退出，超时再 kill（优雅关闭）。"""
        if self._process is None:
            return
        process = self._process
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        self._process = None


# ---- 第 3 层：Server 侧三原语 ----


@dataclass(frozen=True)
class McpToolDef:
    """一个 MCP 工具的定义（对应 tools/list 里的一项）。

    handler 复用第 04 章的 ToolFn：`dict -> str`。
    这也是本章的核心桥接点——MCP 不重新发明"工具怎么执行"。
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolFn
    title: str = ""


@dataclass(frozen=True)
class McpResource:
    """一段可读取的上下文数据（resources/read 的返回内容）。

    uri 用 `scheme://path` 形式，如 `resource://weather/cities`。
    text 直接放字符串，教学项目不需要二进制 MIME 那套。
    """

    uri: str
    name: str
    text: str
    description: str = ""
    mime_type: str = "text/plain"


@dataclass(frozen=True)
class McpPrompt:
    """一个可复用的交互模板（prompts/get 的返回内容）。

    messages 是 `{"role": ..., "content": ...}` 的元组——用 tuple 而不是 list，
    配合 frozen=True 才是真不可变（第 03 章 frozen 浅冻结的坑）。
    """

    name: str
    description: str
    messages: tuple[dict[str, Any], ...] = ()
    arguments: tuple[str, ...] = ()


@dataclass
class SimpleMcpServer:
    """最小 MCP server：把三原语塞进内存，按 method 路由。

    字段：
        page_size:  工具列表分页大小；故意设小以演示 cursor
        ttl_ms:     tools/list 缓存提示，client 据此决定多久不重复拉
        elicitation_handler: 处理"向用户要确认"的回调；None 表示默认拒绝

    Java 类比：一个 Controller，用 Map<String, Function> 做方法路由，
    而不是 if-else 长链。新增原语 = 往 map 里加一条。
    """

    name: str
    version: str = "0.1.0"
    tools: list[McpToolDef] = field(default_factory=list)
    resources: list[McpResource] = field(default_factory=list)
    prompts: list[McpPrompt] = field(default_factory=list)
    page_size: int = 10
    ttl_ms: int = DEFAULT_TTL_MS
    elicitation_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def add_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: ToolFn,
        *,
        title: str = "",
    ) -> None:
        """注册一个工具（教学用便利方法，避免调用方手写 dataclass）。"""
        self.tools.append(McpToolDef(name, description, input_schema, handler, title))

    def add_resource(
        self,
        uri: str,
        name: str,
        text: str,
        *,
        description: str = "",
        mime_type: str = "text/plain",
    ) -> None:
        """注册一段可读取的上下文资源。"""
        self.resources.append(McpResource(uri, name, text, description, mime_type))

    def add_prompt(
        self,
        name: str,
        description: str,
        messages: list[dict[str, Any]],
        *,
        arguments: tuple[str, ...] = (),
    ) -> None:
        """注册一个提示词模板；list 入参转成 tuple 存，防止外部后续改动。"""
        self.prompts.append(McpPrompt(name, description, tuple(messages), tuple(arguments)))

    def capabilities(self) -> dict[str, Any]:
        """声明本 server 支持哪些能力（initialize / discover 都要用）。"""
        return {
            "tools": {"listChanged": True},
            "resources": {},
            "prompts": {},
            "elicitation": {},
        }

    def server_info(self) -> dict[str, str]:
        """server 身份信息，客户端可用来打日志或做兼容性判断。"""
        return {"name": self.name, "version": self.version}

    def _tool_item(self, tool: McpToolDef) -> dict[str, Any]:
        """把内部 ToolDef 转成协议里的 tools/list 项。

        inputSchema 直接透传——它就是第 04 章的 JSON Schema，
        这正是"协议标准化"的收益：模型侧不用为 MCP 学一套新 schema。
        """
        return {
            "name": tool.name,
            "title": tool.title or tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }

    def _handle_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        """握手：返回协议版本、能力、server 信息。

        注意我们**不保存任何 client 状态**——无状态协议，每个请求自带版本。
        """
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": self.capabilities(),
            "serverInfo": self.server_info(),
            "instructions": f"这是 {self.name} MCP server。",
        }

    def _handle_discover(self, params: dict[str, Any]) -> dict[str, Any]:
        """server/discover：跳过握手也能探测能力（教案 8.2.4）。"""
        return self._handle_initialize(params)

    def _handle_tools_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """分页列出工具；cursor 是字符串形式的起始下标。

        为什么分页：一个 server 可能暴露几百个工具，一次性全塞进 prompt
        前缀既费上下文又砸缓存（教案 8.2.4 / 8.2.7）。
        """
        cursor = params.get("cursor")
        start = int(cursor) if cursor else 0
        page = self.tools[start : start + self.page_size]
        end = start + self.page_size
        next_cursor = str(end) if end < len(self.tools) else None
        return {
            "tools": [self._tool_item(tool) for tool in page],
            "nextCursor": next_cursor,
            "ttlMs": self.ttl_ms,
        }

    def _handle_tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        """执行工具，返回 MCP 标准的 CallToolResult。

        结构固定：{"content": [{"type":"text","text":...}], "isError": bool}。
        执行异常不返回 JSON-RPC error（那是协议错误），而是 isError=True
        的观察——跟第 04 章"工具失败是观察不是崩溃"完全一致。
        """
        name = params.get("name", "")
        arguments = params.get("arguments") or {}
        tool = next((item for item in self.tools if item.name == name), None)
        if tool is None:
            raise McpError(
                INVALID_PARAMS,
                f"未知工具 {name}",
                {"available": [item.name for item in self.tools]},
            )
        try:
            text = tool.handler(arguments)
            is_error = False
        except Exception as exc:  # noqa: BLE001 - 工具边界处兜住所有异常
            text = json.dumps(
                {"ok": False, "error": "tool_failed", "message": str(exc)}, ensure_ascii=False
            )
            is_error = True
        return {"content": [{"type": "text", "text": text}], "isError": is_error}

    def _handle_resources_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """列出可读取的资源（只给元数据，正文按需 read）。"""
        return {
            "resources": [
                {
                    "uri": item.uri,
                    "name": item.name,
                    "description": item.description,
                    "mimeType": item.mime_type,
                }
                for item in self.resources
            ],
            "ttlMs": self.ttl_ms,
        }

    def _handle_resources_read(self, params: dict[str, Any]) -> dict[str, Any]:
        """按 uri 读资源正文；找不到是参数错误（-32602）。"""
        uri = params.get("uri", "")
        resource = next((item for item in self.resources if item.uri == uri), None)
        if resource is None:
            raise McpError(INVALID_PARAMS, f"未知资源 {uri}")
        return {
            "contents": [
                {"uri": resource.uri, "mimeType": resource.mime_type, "text": resource.text}
            ]
        }

    def _handle_prompts_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """列出提示词模板。"""
        return {
            "prompts": [
                {
                    "name": item.name,
                    "description": item.description,
                    "arguments": list(item.arguments),
                }
                for item in self.prompts
            ],
            "ttlMs": self.ttl_ms,
        }

    def _handle_prompts_get(self, params: dict[str, Any]) -> dict[str, Any]:
        """取一个模板的完整消息列表。"""
        name = params.get("name", "")
        prompt = next((item for item in self.prompts if item.name == name), None)
        if prompt is None:
            raise McpError(INVALID_PARAMS, f"未知提示词 {name}")
        return {"description": prompt.description, "messages": [dict(m) for m in prompt.messages]}

    def _handle_elicit(self, params: dict[str, Any]) -> dict[str, Any]:
        """Elicitation：让 server 向用户要补充信息或确认（如"删库前点头"）。

        教学简化：真实 MCP 里这个请求由 server 主动发给 client；本项目是同步
        请求/响应传输，所以包装成 client 发起的一次查询，server 调回调给出答复。
        载荷（message / requestedSchema / action / content）与真实协议一致。
        """
        answer = params.get("response") or {"action": "decline"}
        if self.elicitation_handler is not None:
            answer = self.elicitation_handler(params)
        return {
            "action": answer.get("action", "decline"),
            "content": answer.get("content", {}),
        }

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """统一入口：校验信封 → 按 method 路由 → 包装成 JSON-RPC 响应。

        参数：
            request: 已反序列化的 JSON-RPC 请求
        返回：
            响应字典；通知（无 id）返回 None

        Java 类比：DispatcherServlet —— 一个入口，method 当路由 key。
        """
        if request.get("jsonrpc") != JSONRPC_VERSION:
            return jsonrpc_error(-1, INVALID_REQUEST, "jsonrpc 必须是 '2.0'")

        request_id = request.get("id")
        # 通知没有 id：处理完不回响应（这里只接受 notifications/ 前缀）。
        method = request.get("method", "")
        if request_id is None:
            if method.startswith("notifications/"):
                return None
            return jsonrpc_error(-1, INVALID_REQUEST, "普通请求必须带 id")

        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "initialize": self._handle_initialize,
            "server/discover": self._handle_discover,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call,
            "resources/list": self._handle_resources_list,
            "resources/read": self._handle_resources_read,
            "prompts/list": self._handle_prompts_list,
            "prompts/get": self._handle_prompts_get,
            "elicitation/create": self._handle_elicit,
        }
        handler = handlers.get(method)
        if handler is None:
            return jsonrpc_error(request_id, METHOD_NOT_FOUND, f"未知方法 {method}")

        params = request.get("params") or {}
        try:
            result = handler(params)
        except McpError as exc:
            return jsonrpc_error(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # noqa: BLE001 - 协议边界兜底，不能让 server 崩掉
            return jsonrpc_error(request_id, INTERNAL_ERROR, f"server 内部错误：{exc}")
        return jsonrpc_result(request_id, result)


# ---- 第 4 层：Client / Host ----


@dataclass
class McpClient:
    """与**一个** server 的专属连接（Host 每个 server 实例化一个 client）。

    字段：
        cache_tools_list: 是否缓存 tools/list（教案 8.2.6 要求默认打开）
        on_elicitation:   用户确认回调；None 时默认拒绝
        _next_id:         自增请求 id；无状态协议靠它把响应对回请求
        _cached_tools:    tuple 快照（不可变，防止调用方改坏缓存）
    """

    server_name: str
    transport: McpTransport
    cache_tools_list: bool = True
    on_elicitation: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    _next_id: int = field(default=1, init=False, repr=False)
    _cached_tools: tuple[dict[str, Any], ...] | None = field(default=None, init=False, repr=False)
    _cached_at: float = field(default=0.0, init=False, repr=False)
    _ttl_ms: int = field(default=DEFAULT_TTL_MS, init=False, repr=False)

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """底层请求：分配 id → 发信封 → 校验 id 与 error。

        为什么要校验响应 id：多条请求交错时（并发/流水线），只有 id 能
        把响应对回原请求。忽略它是最常见的协议 bug 之一。
        """
        request_id = self._next_id
        self._next_id += 1
        request = jsonrpc_request(method, params, request_id=request_id)
        response = self.transport.send(request)
        if response is None:
            return None  # 通知
        if response.get("id") != request_id:
            raise McpError(INVALID_REQUEST, f"响应 id {response.get('id')} != 请求 id {request_id}")
        return response

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """发一条通知：不带 id，也不等响应（fire-and-forget）。

        不能复用 _request——那个方法必须分配 id 才能把响应对回请求。
        """
        self.transport.send(jsonrpc_request(method, params))

    def _result(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """取 result；把 JSON-RPC error 转成 Python 异常，简化上层代码。"""
        response = self._request(method, params)
        if response is None:
            return {}
        if "error" in response:
            error = response["error"]
            raise McpError(error["code"], error["message"], error.get("data"))
        return response.get("result") or {}

    def initialize(self) -> dict[str, Any]:
        """握手：读取 server 的版本与能力。真实 SDK 在 connect 时自动做。"""
        return self._result("initialize")

    def discover(self) -> dict[str, Any]:
        """跳过握手直接探测能力（教案 8.2.4 的无状态路径）。"""
        return self._result("server/discover")

    def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        """列出全部工具，自动翻完所有 cursor 页，并按 ttlMs 缓存。

        参数：
            refresh: True 强制重新拉（收到 tools/list_changed 通知时用）

        返回：
            工具定义列表（每项含 name / description / inputSchema）

        time.monotonic() 而不是 time.time()：单调时钟不受系统时间调整影响，
        适合算"过了多久"。Java 里对应 System.nanoTime() 而非 currentTimeMillis()。
        """
        fresh = self._cached_tools is not None and time.monotonic() - self._cached_at < (
            self._ttl_ms / 1000
        )
        if self.cache_tools_list and not refresh and fresh:
            return list(self._cached_tools or ())

        collected: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            page = self._result("tools/list", params)
            collected.extend(page.get("tools", []))
            self._ttl_ms = page.get("ttlMs", DEFAULT_TTL_MS)
            cursor = page.get("nextCursor")
            if not cursor:
                break

        self._cached_tools = tuple(collected)
        self._cached_at = time.monotonic()
        return list(collected)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """调用一个工具，拿到原始 CallToolResult（含 content 与 isError）。"""
        return self._result("tools/call", {"name": name, "arguments": arguments or {}})

    def list_resources(self) -> list[dict[str, Any]]:
        """列出资源元数据——只读清单，正文要用 read_resource 按需拉。"""
        return self._result("resources/list").get("resources", [])

    def read_resource(self, uri: str) -> list[dict[str, Any]]:
        """按 uri 读取资源正文。"""
        return self._result("resources/read", {"uri": uri}).get("contents", [])

    def list_prompts(self) -> list[dict[str, Any]]:
        """列出可复用的提示词模板。"""
        return self._result("prompts/list").get("prompts", [])

    def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[dict[str, Any]]:
        """取模板的消息列表。"""
        params: dict[str, Any] = {"name": name}
        if arguments:
            params["arguments"] = arguments
        return self._result("prompts/get", params).get("messages", [])

    def notify_tools_changed(self) -> None:
        """发一条无 id 的通知：server 工具清单变了。

        客户端收到后应 refresh=True 重拉；但注意这会改变 prompt 前缀，
        长对话中途热更新等于砸缓存（教案 8.2.6）。
        """
        self._notify("notifications/tools/list_changed", {"server": self.server_name})

    def elicit(self, message: str, *, requested_schema: dict[str, Any]) -> dict[str, Any]:
        """请求用户补充信息 / 确认操作（Elicitation）。

        参数：
            message:          给用户看的说明
            requested_schema: 期望用户回答的 JSON Schema
        返回：
            {"action": "accept"|"decline"|"cancel", "content": {...}}

        教学简化见 SimpleMcpServer._handle_elicit 的说明。
        """
        answer = self.on_elicitation({"message": message, "requestedSchema": requested_schema})
        if answer is None:
            answer = {"action": "decline"}
        return self._result(
            "elicitation/create",
            {"message": message, "requestedSchema": requested_schema, "response": answer},
        )

    def close(self) -> None:
        """关闭底层传输。"""
        self.transport.close()


def mcp_tool_spec(client: McpClient, definition: dict[str, Any]) -> ToolSpec:
    """把一条 MCP 工具定义桥接成第 04 章的 ToolSpec。

    这是"MCP 接进 Agent Loop"的关键适配器：
      - description / inputSchema 原样搬过来（它们本来就是 JSON Schema）
      - handler 闭包里调 client.call_tool()，把 MCP 的 CallToolResult
        摊平成一条观察字符串
      - strict=False：MCP 的 schema 由 server 定义，不能由我们强制
        additionalProperties:false，否则合法字段会被第 04 章校验器误杀
    """
    name = definition["name"]

    def handler(args: dict[str, Any]) -> str:
        """把一次 MCP 调用翻译成 role="tool" 的观察文本。"""
        result = client.call_tool(name, args)
        texts = [
            item.get("text", "")
            for item in result.get("content", [])
            if item.get("type") == "text"
        ]
        text = "\n".join(texts) or json.dumps(result, ensure_ascii=False)
        if result.get("isError"):
            # 转成第 04 章的结构化错误，模型看到后能换工具或改参数（自愈）。
            return error_result(
                "mcp_tool_error", message=text, tool=name, server=client.server_name
            )
        return text

    return ToolSpec(
        name=name,
        description=definition.get("description", ""),
        parameters=definition.get("inputSchema", {"type": "object", "properties": {}}),
        handler=handler,
        strict=False,
    )


@dataclass
class McpHost:
    """Host：协调一个或多个 Client，把远端工具聚合成一个注册表。

    字段：
        clients:  server 名 → client
        enabled:  白名单；None 表示全开。渐进式发现时先只启用高频 server，
                  避免一次性把几百个工具塞进 prompt 前缀（教案 8.2.4）。
    """

    clients: dict[str, McpClient] = field(default_factory=dict)
    enabled: tuple[str, ...] | None = None

    def connect(
        self,
        name: str,
        transport: McpTransport,
        *,
        cache_tools_list: bool = True,
        on_elicitation: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> McpClient:
        """为某个 server 建专属 client 并握手，然后登记到 Host。"""
        client = McpClient(name, transport, cache_tools_list, on_elicitation)
        client.initialize()
        self.clients[name] = client
        return client

    def _active_clients(self) -> list[McpClient]:
        """只返回被启用的 client；enabled=None 时全返回。"""
        if self.enabled is None:
            return list(self.clients.values())
        return [self.clients[name] for name in self.enabled if name in self.clients]

    def tool_registry(self, *, prefix: str = "mcp") -> ToolRegistry:
        """把所有启用 server 的工具聚合成一个 ToolRegistry。

        命名空间：`<prefix>_<server>_<tool>`，如 `mcp_weather_get_weather`。
        这是第 04 章 4.3.2 的前缀原则在多 server 场景的落地——
        没有它，两个 server 的 `search` 会互相覆盖。

        用 dataclasses.replace 改 frozen 的 ToolSpec：不原地改，生成新对象。
        """
        registry = ToolRegistry()
        for client in self._active_clients():
            for definition in client.list_tools():
                spec = mcp_tool_spec(client, definition)
                namespaced = replace(
                    spec,
                    name=f"{prefix}_{client.server_name}_{spec.name}",
                    description=f"[{client.server_name}] {spec.description}",
                )
                registry.register(namespaced)
        return registry

    def prompt_messages(self) -> list[dict[str, Any]]:
        """把所有 server 的 prompt 模板展开成一个消息列表。

        注意：这会进 prompt 前缀，别一次拉太多——模板也是上下文。
        """
        messages: list[dict[str, Any]] = []
        for client in self._active_clients():
            for prompt in client.list_prompts():
                messages.extend(client.get_prompt(prompt["name"]))
        return messages

    def resource_index(self) -> list[tuple[str, str]]:
        """列出所有 server 的资源 uri（正文按需读，不预先塞进上下文）。"""
        return [
            (client.server_name, resource["uri"])
            for client in self._active_clients()
            for resource in client.list_resources()
        ]

    def close(self) -> None:
        """关闭所有 client 的传输（子进程要收干净）。"""
        for client in self.clients.values():
            client.close()


# ---- 第 5 层：代码执行模式（教案 8.2.7 的骨架） ----

_JSON_TYPE_TO_PY: dict[str, str] = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
}


def render_code_api_stub(name: str, definition: dict[str, Any]) -> str:
    """把一个 MCP 工具渲染成"代码 API"的函数签名桩。

    目的不是真执行，而是演示 Just-in-time 加载：模型先 `ls` 目录，
    只读它要用的那几个签名，然后写代码调用——工具定义不再常驻上下文。
    """
    schema = definition.get("inputSchema", {})
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    args: list[str] = []
    for key, decl in properties.items():
        annotation = _JSON_TYPE_TO_PY.get(decl.get("type", ""), "Any")
        # 非必填参数给默认值 None，签名更像真实 Python 代码。
        args.append(
            f"{key}: {annotation}" if key in required else f"{key}: {annotation} | None = None"
        )
    signature = ", ".join(args)
    description = definition.get("description", "").replace("\n", " ")
    return f'def {name}({signature}) -> str:\n    """{description}"""\n    ...\n'


def build_code_api_index(host: McpHost) -> dict[str, str]:
    """把 Host 的工具物化成虚拟文件树：路径 → 函数桩源码。

    返回：
        {"servers/<server>/<tool>.py": "def ..."}

    这就是官方"Code execution with MCP"思路的最小骨架：目录树是索引，
    文件内容按需加载。真正的代码执行器必须沙箱化，那是第 11 章的事。
    """
    index: dict[str, str] = {}
    for client in host._active_clients():
        for definition in client.list_tools():
            name = definition["name"]
            path = f"servers/{client.server_name}/{name}.py"
            index[path] = render_code_api_stub(name, definition)
    return index


# ---- 第 6 层：演示 server 与 stdio 入口 ----


def build_weather_server() -> SimpleMcpServer:
    """工厂：造一个天气 server（教案 8.2.5 的最小示例，用结构化结果）。"""
    server = SimpleMcpServer("weather", page_size=1)

    def get_weather(args: dict[str, Any]) -> str:
        city = args.get("city", "")
        return json.dumps(
            {"ok": True, "city": city, "weather": "晴", "temp_c": 26}, ensure_ascii=False
        )

    def search(args: dict[str, Any]) -> str:
        keyword = args.get("keyword", "")
        matches = [city for city in ("北京", "上海", "深圳") if keyword in city]
        return json.dumps({"ok": True, "matches": matches}, ensure_ascii=False)

    server.add_tool(
        "get_weather",
        "查询指定城市当前天气。仅在用户询问天气或出行穿衣时调用；不用于查询日期。",
        {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名"}},
            "required": ["city"],
        },
        get_weather,
        title="天气查询",
    )
    server.add_tool(
        "search",
        "按关键字搜索已有城市数据。仅在需要筛选城市时调用；不用于查询天气。",
        {
            "type": "object",
            "properties": {"keyword": {"type": "string"}},
            "required": ["keyword"],
        },
        search,
    )
    server.add_resource(
        "resource://weather/cities",
        "城市清单",
        "北京、上海、深圳",
        description="已接入天气查询的城市列表",
    )
    server.add_prompt(
        "weather_report",
        "生成天气出行建议的 few-shot 模板",
        [
            {"role": "system", "content": "你是天气助手，只回答天气与穿衣建议。"},
            {"role": "user", "content": "上海适合跑步吗？"},
        ],
        arguments=("city",),
    )
    return server


def build_notes_server() -> SimpleMcpServer:
    """工厂：造第二个 server，专门演示同名工具的命名空间隔离。"""

    def search(args: dict[str, Any]) -> str:
        keyword = args.get("keyword", "")
        return json.dumps(
            {"ok": True, "notes": [f"笔记：{keyword}"], "source": "notes"}, ensure_ascii=False
        )

    server = SimpleMcpServer("notes", page_size=10)
    server.add_tool(
        "search",
        "搜索本地笔记。仅在用户问历史记录/笔记时调用；不要用它查天气。",
        {
            "type": "object",
            "properties": {"keyword": {"type": "string"}},
            "required": ["keyword"],
        },
        search,
    )
    return server


def serve_stdio(server: SimpleMcpServer) -> None:
    """把 server 挂到 stdio 上：一行进、一行出，直到 stdin 关闭。

    注意：stdout 是协议通道，任何 print 调试都会破坏协议；日志只能走 stderr。
    """
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            response = jsonrpc_error(-1, PARSE_ERROR, "请求不是合法 JSON")
        else:
            if not isinstance(request, dict):
                response = jsonrpc_error(-1, INVALID_REQUEST, "请求必须是 JSON 对象")
            else:
                response = server.handle(request)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    # 作为 stdio server 启动：`python -m agentlab.kernel.mcp`
    serve_stdio(build_weather_server())
