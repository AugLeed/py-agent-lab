"""第 01 章 · 框架对照：用 pydantic 重写协议层。

手写版（kernel/protocol.py）让你看清数据结构；这一版让你看清框架替你做了什么：

    - 自动类型校验（传错类型直接报错，不用手写 if isinstance）
    - model_dump() / model_dump_json() 序列化（对标 Jackson ObjectMapper）
    - 装饰器扩展校验规则（对标 Bean Validation 的注解）

学完这一页再回头看 dataclass，你会更清楚"轻量"和"全能"的取舍。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from agentlab.kernel.protocol import Message, ToolCall


class ToolCallModel(BaseModel):
    id: str
    name: str
    arguments: dict[str, object] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("工具名不能为空")
        return value


class MessageModel(BaseModel):
    role: str
    content: str = ""
    tool_calls: list[ToolCallModel] = Field(default_factory=list)
    tool_call_id: str | None = None

    @field_validator("role")
    @classmethod
    def valid_role(cls, value: str) -> str:
        if value not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"非法角色：{value}")
        return value


def from_kernel(message: Message) -> MessageModel:
    return MessageModel(
        role=message.role,
        content=message.content,
        tool_calls=[
            ToolCallModel(id=c.id, name=c.name, arguments=c.arguments)
            for c in message.tool_calls
        ],
        tool_call_id=message.tool_call_id,
    )


def to_kernel(message: MessageModel) -> Message:
    return Message(
        role=message.role,  # type: ignore[arg-type]
        content=message.content,
        tool_calls=[
            ToolCall(id=c.id, name=c.name, arguments=dict(c.arguments))
            for c in message.tool_calls
        ],
        tool_call_id=message.tool_call_id,
    )


if __name__ == "__main__":
    model = MessageModel(
        role="assistant",
        content="",
        tool_calls=[{"id": "1", "name": "get_time", "arguments": {}}],
    )
    print(model.model_dump_json(indent=2, ensure_ascii=False))
    try:
        MessageModel(role="alien", content="hi")
    except ValueError as exc:
        print("校验生效：", exc)
