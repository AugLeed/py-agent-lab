"""第 04 章验收：工具定义工程、参数校验、错误自愈、边界处理、命名空间。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentlab.kernel.loop import (
    AgentLoop,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
)
from agentlab.kernel.protocol import Message, ToolCall
from agentlab.kernel.tool import (
    build_file_registry,
    build_support_registry,
    error_result,
    ok_result,
    safe_read_file,
    think,
)


def _as_dict(text: str) -> dict[str, Any]:
    """把工具的观察字符串解析回 dict，便于按字段断言。"""
    return json.loads(text)


def test_strict_schema_has_required_fields() -> None:
    """schema 含 strict / additionalProperties / required / enum（教案 4.1）。"""
    schema = build_support_registry().schemas()[1]["function"]
    assert schema["name"] == "support_refund"
    assert schema["strict"] is True
    params = schema["parameters"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["order_id", "refund_reason"]
    assert params["properties"]["refund_reason"]["enum"] == [
        "wrong_item",
        "damaged",
        "changed_mind",
    ]


def test_default_tools_keep_second_chapter_shape() -> None:
    """默认注册表仍是两个工具，但 schema 已升级为严格版。"""
    registry = build_default_registry()
    assert registry.names() == ["get_time", "calculator"]
    for schema in registry.schemas():
        assert schema["function"]["strict"] is True
        assert schema["function"]["parameters"]["additionalProperties"] is False


def test_missing_required_argument_is_actionable() -> None:
    """缺必填字段 → ok=false + missing + hint，模型能一次改对。"""
    result = _as_dict(
        build_support_registry().dispatch(
            ToolCall("c1", "support_refund", {"order_id": "O123"})
        )
    )
    assert result["ok"] is False
    assert result["error"] == "missing_arguments"
    assert result["missing"] == ["refund_reason"]
    assert "请补充" in result["hint"]


def test_unexpected_argument_is_blocked_in_strict_mode() -> None:
    """strict 模式下多传幻觉字段会被拦下（第 04 章修掉的真 bug）。"""
    result = _as_dict(
        build_support_registry().dispatch(
            ToolCall(
                "c2",
                "support_refund",
                {"order_id": "O123", "refund_reason": "damaged", "hallucinated": 1},
            )
        )
    )
    assert result["error"] == "unexpected_arguments"
    assert result["unexpected"] == ["hallucinated"]


def test_wrong_type_and_enum_are_rejected() -> None:
    """类型错与枚举错各自给出精确错误码。"""
    registry = build_support_registry()
    wrong_type = _as_dict(
        registry.dispatch(
            ToolCall("c3", "support_refund", {"order_id": 123, "refund_reason": "damaged"})
        )
    )
    assert wrong_type["error"] == "wrong_type"
    assert wrong_type["expected"] == "string"

    wrong_enum = _as_dict(
        registry.dispatch(
            ToolCall("c4", "support_refund", {"order_id": "O123", "refund_reason": "because"})
        )
    )
    assert wrong_enum["error"] == "invalid_enum"
    assert "wrong_item" in wrong_enum["allowed"]


def test_bool_is_not_accepted_as_integer() -> None:
    """bool 是 int 的子类，integer 校验要显式排除 True/False。"""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "needs_int",
            "",
            {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            lambda args: ok_result({"n": args["n"]}),
        )
    )
    assert _as_dict(registry.dispatch(ToolCall("c", "needs_int", {"n": True})))["error"] == (
        "wrong_type"
    )


def test_unknown_tool_lists_available_names() -> None:
    """未知工具错误带可用名单，让模型一次改对（ACI 原则 4）。"""
    result = _as_dict(
        build_support_registry().dispatch(ToolCall("c", "refund", {}))
    )
    assert result["error"] == "unknown_tool"
    assert "未知工具 refund" in result["message"]
    assert "support_refund" in result["available"]


def test_tool_exception_becomes_structured_observation() -> None:
    """工具抛异常不终止 Loop，转成 ok=false 的结构化观察。"""

    def boom(args: dict[str, Any]) -> str:
        raise RuntimeError("工具炸了")

    registry = ToolRegistry()
    registry.register(ToolSpec("boom", "", {}, boom))
    result = _as_dict(registry.dispatch(ToolCall("c", "boom", {})))
    assert result["ok"] is False
    assert result["error"] == "tool_failed"
    assert "工具炸了" in result["message"]


def test_error_result_carries_message_for_compat() -> None:
    """error_result 同时带机器码和中文 message，兼容第 02 章的观察文本。"""
    assert _as_dict(error_result("x", message="中文说明", hint="改一下")) == {
        "ok": False,
        "error": "x",
        "message": "中文说明",
        "hint": "改一下",
    }


def test_safe_read_file_truncates_and_marks() -> None:
    """文件工具截断长内容并显式标记 truncated=True，保护上下文。"""
    result = _as_dict(
        safe_read_file({"path": str(Path(__file__)), "max_chars": 12})
    )
    assert result["ok"] is True
    assert result["truncated"] is True
    assert len(result["content"]) == 12
    assert result["bytes"] > 12


def test_safe_read_file_missing_path_is_actionable() -> None:
    """文件不存在 → not_found + 具体路径，模型能换路径重试。"""
    result = _as_dict(safe_read_file({"path": "/no/such/file"}))
    assert result["error"] == "not_found"
    assert result["path"] == "/no/such/file"
    assert "重试" in result["hint"]


def test_think_tool_is_low_cost() -> None:
    """think 暂停键返回确认，不回显原文（token 效率）。"""
    result = _as_dict(think({"note": "先查再算"}))
    assert result == {"ok": True, "acknowledged": True, "note_length": 4}


def test_namespaces_are_grouped_by_prefix() -> None:
    """客服与文件工具集用前缀分组，避免撞名（教案 4.3.2 原则 2）。"""
    assert all(name.startswith("support_") for name in build_support_registry().names())
    assert "file_read" in build_file_registry().names()
    assert len(build_support_registry().names()) == 3


def test_loop_with_strict_tools_still_converges() -> None:
    """严格 schema + 校验不破坏 Loop：Mock 调 get_time 后照样收敛。"""
    from agentlab.kernel.model import MockChatModel

    class RecordingModel(MockChatModel):
        def __init__(self) -> None:
            self.schemas_seen: list[list[dict[str, Any]]] = []

        def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> Any:
            self.schemas_seen.append(tools)
            return super().chat(messages, tools)

    model = RecordingModel()
    loop = AgentLoop(model=model, tools=build_default_registry())
    answer = loop.run("现在几点？")
    assert "执行结果" in answer  # Mock 的最终回答格式
    assert "2026-" in answer  # 工具观察里的当前时间已回填
    assert model.schemas_seen[0][0]["function"]["strict"] is True
