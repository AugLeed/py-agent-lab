"""第 03 章验收：提示词层的四段结构、静态放前、与 Loop 的接入。"""

from __future__ import annotations

from typing import Any

from agentlab.kernel.loop import AgentLoop, build_default_registry
from agentlab.kernel.model import ChatModel, MockChatModel
from agentlab.kernel.prompt import (
    PromptLayer,
    build_system_prompt,
    default_prompt,
    tool_use_example_prompt,
)
from agentlab.kernel.protocol import ChatResponse, Message


class ScriptedModel(ChatModel):
    """测试假大脑：按剧本逐轮返回，并记下每轮收到的完整历史。"""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Message]] = []

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        self.seen.append(list(messages))
        return self._responses.pop(0)


def test_system_prompt_has_four_sections() -> None:
    """四段结构齐全：角色目标 + 工作方式 + 边界 + 输出。"""
    system = build_system_prompt(
        role="助手",
        goal="回答问题",
        workflow=("先理解", "再作答"),
        boundaries=("不臆造",),
        output="中文简洁",
    )
    assert "你是 助手" in system
    assert "## 工作方式" in system and "1. 先理解" in system and "2. 再作答" in system
    assert "## 边界" in system and "- 不臆造" in system
    assert "## 输出" in system and "- 中文简洁" in system


def test_build_messages_static_first_dynamic_last() -> None:
    """静态放前、动态放后：system → 示例 → user，且问题在最后。"""
    layer = PromptLayer(
        system="SYSTEM",
        examples=(Message("user", "示例问"), Message("assistant", "示例答")),
    )
    messages = layer.build_messages("真问题")

    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0].content == "SYSTEM"
    assert messages[-1].content == "真问题"  # 唯一动态部分垫底


def test_build_messages_returns_fresh_list() -> None:
    """每次构造新列表，上一轮的历史不会污染下一轮。"""
    layer = PromptLayer(system="S", examples=(Message("user", "e"),))
    first = layer.build_messages("问题1")
    first.append(Message("assistant", "污染"))

    second = layer.build_messages("问题2")
    # system + 示例 + user 共 3 条，没有带上一条 append 的"污染"
    assert len(second) == 3
    assert all(m.content != "污染" for m in second)
    assert layer.examples[0].content == "e"  # 示例本身也没被改


def test_frozen_prompt_layer_is_immutable() -> None:
    """frozen=True 挡住字段改写；tuple 示例挡住内容增删。"""
    from dataclasses import FrozenInstanceError

    import pytest

    layer = default_prompt()
    with pytest.raises(FrozenInstanceError):
        layer.system = "改写"  # type: ignore[misc]
    assert isinstance(layer.examples, tuple)


def test_tool_use_example_has_full_protocol() -> None:
    """少样本示例覆盖完整工具往返：user → 调用 → 观察 → 回答。"""
    layer = tool_use_example_prompt()
    assert [m.role for m in layer.examples] == ["user", "assistant", "tool", "assistant"]
    assert layer.examples[1].tool_calls[0].name == "get_weather"
    assert layer.examples[2].tool_call_id == layer.examples[1].tool_calls[0].id


def test_loop_with_prompt_puts_system_first() -> None:
    """接入 Loop 后，system 进入历史首位且每轮都保留。"""
    layer = PromptLayer(system="SYSTEM", examples=(Message("user", "示例"),))
    model = ScriptedModel([ChatResponse(Message("assistant", "答"))])
    loop = AgentLoop(
        model=model, tools=build_default_registry(), prompt=layer
    )

    assert loop.run("真问题") == "答"
    first_round = model.seen[0]
    assert first_round[0].role == "system"
    assert first_round[0].content == "SYSTEM"
    assert first_round[-1].content == "真问题"
    assert len(first_round) == 3  # system + 示例 + user


def test_loop_without_prompt_keeps_ch02_behavior() -> None:
    """不传 prompt 时退回第 02 章行为：历史从裸 user 开始。"""
    model = ScriptedModel([ChatResponse(Message("assistant", "答"))])
    loop = AgentLoop(model=model, tools=build_default_registry())

    assert loop.run("你好") == "答"
    assert len(model.seen[0]) == 1
    assert model.seen[0][0].role == "user"


def test_mock_model_still_runs_with_prompt() -> None:
    """默认提示词层 + Mock 模型能完整闭环，工具往返不受影响。"""
    loop = AgentLoop(
        model=MockChatModel(),
        tools=build_default_registry(),
        prompt=default_prompt(),
    )
    assert "执行结果" in loop.run("现在几点？")
