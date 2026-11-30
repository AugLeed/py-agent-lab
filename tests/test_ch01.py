"""第 01 章验收：对接 LLM 的协议与模型。"""

from __future__ import annotations

import pytest

from agentlab.framework.pydantic_model import MessageModel
from agentlab.kernel.model import MockChatModel, OpenAiChatModel
from agentlab.kernel.protocol import Message, ToolCall


def test_message_default_factory_is_not_shared() -> None:
    """Python 经典坑：可变默认参数会共享同一个对象。"""
    first = Message("user", "a")
    second = Message("user", "b")
    first.tool_calls.append(object())  # type: ignore[arg-type]
    assert second.tool_calls == []


def test_mock_chat_returns_text() -> None:
    response = MockChatModel().chat([Message("user", "你好")])
    assert response.message.role == "assistant"
    assert "Mock 模型" in response.message.content
    assert response.message.tool_calls == []


def test_mock_chat_emits_tool_call_protocol() -> None:
    response = MockChatModel().chat([Message("user", "现在几点？")])
    assert response.finish_reason == "tool_calls"
    assert response.message.tool_calls[0].name == "get_time"


def test_pydantic_validation() -> None:
    message = MessageModel(role="assistant", content="hi")
    assert message.model_dump()["role"] == "assistant"
    with pytest.raises(ValueError):
        MessageModel(role="alien", content="hi")


def test_openai_payload_serialization() -> None:
    """不联网也能验证请求体：工具调用按协议展开成 function 字段。"""
    payload = OpenAiChatModel._to_dict(
        Message(
            "assistant",
            content="",
            tool_calls=[ToolCall(id="1", name="get_time", arguments={})],
        )
    )
    assert payload["tool_calls"][0]["function"]["name"] == "get_time"
