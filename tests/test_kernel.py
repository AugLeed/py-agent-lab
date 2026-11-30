"""内核验收测试：对标 JUnit， pytest 的 assert 直接写表达式即可。"""

from __future__ import annotations

import pytest

from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import MockChatModel
from agentlab.kernel.protocol import Message, ToolCall
from agentlab.kernel.tool import Toolbox, calculator, register_builtin_tools


def test_message_default_factory_is_not_shared() -> None:
    """Python 经典坑：可变默认参数会共享同一个对象。"""
    first = Message("user", "a")
    second = Message("user", "b")
    first.tool_calls.append(object())  # type: ignore[arg-type]
    assert second.tool_calls == []


def test_calculator() -> None:
    assert calculator("365 * 24 * 3600") == "31536000"
    assert calculator("1 / 2") == "0.5"


def test_calculator_rejects_injection() -> None:
    with pytest.raises(ValueError):
        calculator("__import__('os').system('echo hack')")


def test_toolbox_execute_turns_error_into_observation() -> None:
    tools = register_builtin_tools(Toolbox())
    missing = tools.execute(ToolCall(id="1", name="not_exists", arguments={}))
    assert "未注册工具" in missing
    failed = tools.execute(
        ToolCall(id="2", name="calculator", arguments={"expression": "1 / 0"})
    )
    assert "工具执行失败" in failed


def test_mock_loop_calls_tools_and_finishes() -> None:
    tools = register_builtin_tools(Toolbox())
    loop = AgentLoop(MockChatModel(), tools)
    answer = loop.run("现在几点？顺便算 365 * 24 * 3600")
    assert "执行结果" in answer
    assert "31536000" in answer
    assert any(m.role == "tool" for m in loop.history)
    assert loop.history[0].role == "system"


def test_mock_loop_plain_chat() -> None:
    loop = AgentLoop(MockChatModel(), register_builtin_tools(Toolbox()))
    assert "Mock 模型" in loop.run("你好")
