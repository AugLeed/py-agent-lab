"""第 04 章 · 工具层。

Tool 是 Agent 的"手脚"：name / description / JSON Schema / handler 四件套。
Toolbox 是注册中心，相当于 Java 里的 Map<String, Tool> + 统一执行边界。
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from agentlab.kernel.protocol import ToolCall

Handler = Callable[..., str]


@dataclass
class Tool:
    """一个工具的定义。handler 是普通 Python 函数，签名要和 parameters 对应。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler

    def schema(self) -> dict[str, Any]:
        """转成 OpenAI 兼容的 tools 参数格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class Toolbox:
    """工具注册中心 + 执行边界。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, call: ToolCall) -> str:
        """执行工具；异常必须变成字符串回填给模型，让它自我纠正。"""
        tool = self._tools.get(call.name)
        if tool is None:
            return f"错误：未注册工具 {call.name}，可用工具：{list(self._tools)}"
        try:
            return str(tool.handler(**call.arguments))
        except Exception as exc:  # noqa: BLE001 —— 执行边界故意兜住所有异常
            return f"工具执行失败：{type(exc).__name__}: {exc}"

    def names(self) -> list[str]:
        return list(self._tools)


# ---------------------------------------------------------------------------
# 内置教学工具
# ---------------------------------------------------------------------------

_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _eval_node(node: ast.AST) -> float:
    """只解释四则运算的白名单 AST，不用 eval——这是安全边界的经典写法。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError(f"不支持的语法节点：{type(node).__name__}")


def calculator(expression: str) -> str:
    """计算算术表达式，仅支持数字和 + - * / ** 及括号。"""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        value = _eval_node(tree.body)
        return str(int(value)) if value.is_integer() else str(value)
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"无法计算表达式 {expression!r}: {exc}") from exc


def get_time() -> str:
    """返回当前本地时间。"""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def register_builtin_tools(toolbox: Toolbox) -> Toolbox:
    """一行一个工具，加新能力不用改 Loop。"""
    toolbox.register(
        Tool(
            name="get_time",
            description="查询当前日期和时间。用户问现在几点、今天日期时调用。",
            parameters={"type": "object", "properties": {}},
            handler=get_time,
        )
    )
    toolbox.register(
        Tool(
            name="calculator",
            description="计算算术表达式。用户要求计算、算数时调用。",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "合法算术表达式，如 '365 * 24 * 3600'",
                    }
                },
                "required": ["expression"],
            },
            handler=calculator,
        )
    )
    return toolbox
