"""第 02 章验收：最小 Agent Loop 的三个不变量。"""

from __future__ import annotations

from typing import Any

from agentlab.kernel.loop import (
    AgentLoop,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
    calculate,
)
from agentlab.kernel.model import ChatModel, MockChatModel
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall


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


def test_loop_returns_final_answer_in_one_step() -> None:
    """模型不请求工具时，一轮就收敛。"""
    model = ScriptedModel([ChatResponse(Message("assistant", "你好"))])
    loop = AgentLoop(model=model, tools=build_default_registry())

    assert loop.run("你好") == "你好"
    assert len(model.seen) == 1
    assert len(model.seen[0]) == 1  # 只有用户消息


def test_loop_appends_tool_result_and_grows_history() -> None:
    """工具结果作为 role="tool" 消息回填，历史只增不改。"""
    tool_call = ToolCall(id="c1", name="get_time", arguments={})
    first = ChatResponse(
        Message("assistant", "", tool_calls=[tool_call]), finish_reason="tool_calls"
    )
    second = ChatResponse(Message("assistant", "现在是 2026 年"))
    model = ScriptedModel([first, second])
    loop = AgentLoop(model=model, tools=build_default_registry())

    assert loop.run("现在几点？") == "现在是 2026 年"

    # 第一轮：只有 user；第二轮：user + 模型的 tool_calls 消息 + tool 观察
    assert [len(messages) for messages in model.seen] == [1, 3]
    round_two = model.seen[1]
    assert round_two[1].tool_calls == [tool_call]
    assert round_two[2].role == "tool"
    assert round_two[2].tool_call_id == "c1"
    assert "2026" in round_two[2].content  # 真实工具输出进了历史


def test_event_hook_receives_every_phase() -> None:
    """on_event 回调能拿到每一步，可用来做日志/可视化。"""
    tool_call = ToolCall(id="c1", name="get_time", arguments={})
    model = ScriptedModel(
        [
            ChatResponse(
                Message("assistant", "", tool_calls=[tool_call]),
                finish_reason="tool_calls",
            ),
            ChatResponse(Message("assistant", "完毕")),
        ]
    )
    events: list[tuple[str, dict[str, Any]]] = []
    loop = AgentLoop(
        model=model,
        tools=build_default_registry(),
        on_event=lambda name, payload: events.append((name, payload)),
    )

    loop.run("现在几点？")

    assert [name for name, _ in events] == [
        "model_response",
        "tool_result",
        "model_response",
        "final",
    ]
    assert events[0][1]["tool_calls"] == ["get_time"]
    assert events[-1][1]["answer"] == "完毕"


def test_max_steps_is_a_fuse() -> None:
    """模型一直请求工具时，步数上限兜底，不会无限循环。"""
    endless = ChatResponse(
        Message("assistant", "", tool_calls=[ToolCall("c", "get_time", {})]),
        finish_reason="tool_calls",
    )
    model = ScriptedModel([endless] * 5)
    loop = AgentLoop(model=model, tools=build_default_registry(), max_steps=3)

    assert loop.run("一直问") == "达到最大步数（3），任务未完成"
    assert len(model.seen) == 3


def test_unknown_tool_becomes_error_observation() -> None:
    """未知工具不抛异常，返回明确错误让模型自愈。"""
    registry = ToolRegistry()
    result = registry.dispatch(ToolCall("c", "not_exists", {}))

    assert "未知工具" in result


def test_tool_exception_converted_to_string() -> None:
    """工具内部抛异常，在 dispatch 边界被转成观察。"""

    def boom(args: dict[str, Any]) -> str:
        raise RuntimeError("工具炸了")

    registry = ToolRegistry()
    registry.register(ToolSpec("boom", "", {}, boom))

    result = registry.dispatch(ToolCall("c", "boom", {}))
    assert "执行失败" in result and "工具炸了" in result


def test_calculate_is_safe() -> None:
    """计算器只求值四则运算，拒绝属性访问这类注入。"""
    assert calculate({"expression": "(1+2)*3"}) == "9"
    assert "失败" in calculate({"expression": "__import__('os')"})
    assert "失败" in calculate({"expression": "1/0"})


def test_mock_model_runs_through_loop() -> None:
    """真实演示路径：Mock 模型 + 默认注册表能完整闭环。"""
    loop = AgentLoop(model=MockChatModel(), tools=build_default_registry())
    assert "执行结果" in loop.run("现在几点？")
