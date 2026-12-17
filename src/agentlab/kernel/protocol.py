"""第 01 章 · 对接 LLM —— 协议三件套。

Java 类比：这三类就是 DTO，但用 ``@dataclass`` 省掉了构造器/getter/setter/equals 样板。
三个不变量（全书反复出现）：

1. 历史单向生长：Message 只能 append，不能改写。
2. 工具结果是一种独立的 role="tool" 消息，不是普通文本。
3. tool_calls 是结构化的（名字 + 参数字典），不是让模型输出 JSON 字符串再正则解析。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]
FinishReason = Literal["stop", "tool_calls", "length"]


@dataclass
class ToolCall:
    """模型请求执行的一个工具调用。"""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """对话中的一条消息。

    Java 陷阱提醒：``field(default_factory=list)`` 不能写成 ``= []``。
    后者是 Python 里最经典的坑——默认值只在定义时创建一次，所有实例共享同一个列表。
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None


@dataclass
class ChatResponse:
    """模型一次返回的完整结果。

    第 12 章新增 ``input_transformations``：服务端给出的输入变换列表，
    其中的 prefix_mismatch 用来做上线前审计（教案 12.11）。
    有默认值，所以前面所有章节构造 ChatResponse 的代码都不用改。
    """

    message: Message
    finish_reason: FinishReason = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    input_transformations: list[dict[str, Any]] = field(default_factory=list)
