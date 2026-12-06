"""第 07 章验收：三原语整合决策层 + 模型自主 Memory 工具。"""

from __future__ import annotations

import json
import tempfile
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from agentlab.kernel.context import CLEARED_PLACEHOLDER
from agentlab.kernel.memory_tool import (
    FileMemoryStore,
    MemoryStore,
    build_memory_registry,
    memory_system_prompt,
)
from agentlab.kernel.policy import (
    ContextPolicy,
    ContextStats,
    apply_policy,
    build_compact_instructions,
    clear_with_policy,
)
from agentlab.kernel.protocol import Message, ToolCall


def _summary(messages: list[Message]) -> str:
    """测试用摘要器：把消息内容拼成可预测的字符串，便于断言原样透传。"""
    return "摘要:" + "|".join(m.content for m in messages)


def _tool_history() -> list[Message]:
    """造一段含三种工具结果的历史：第一笔记忆快照不可再生，后两笔可重新获取。"""
    return [
        Message(
            "assistant",
            "",
            tool_calls=[
                ToolCall("c1", "memory_view", {}),
                ToolCall("c2", "search", {}),
                ToolCall("c3", "search", {}),
            ],
        ),
        Message("tool", "记忆快照", tool_call_id="c1"),
        Message("tool", "大段搜索结果 A", tool_call_id="c2"),
        Message("tool", "大段搜索结果 B", tool_call_id="c3"),
    ]


# --- profiling -------------------------------------------------------------


def test_stats_observe_accumulates_per_tool() -> None:
    stats = ContextStats()
    stats.observe("search", "x" * 10)
    stats.observe("search", "y" * 5)
    stats.observe("", "z" * 3)  # 空工具名只计总量
    assert stats.tool_result_chars == 18
    assert stats.by_tool == {"search": 15}
    stats.observe("search", "")  # 空输出不计数
    assert stats.tool_result_chars == 18


def test_stats_report_sorts_by_size_and_limits_top_n() -> None:
    stats = ContextStats()
    stats.observe("small", "s" * 2)
    stats.observe("big", "b" * 20)
    stats.observe("mid", "m" * 10)
    report = stats.report(top_n=2)
    assert report["top_tools"] == [("big", 20), ("mid", 10)]
    assert report["tool_result_chars"] == 32


def test_stats_recommend_follows_decision_table() -> None:
    stats = ContextStats()
    assert stats.recommend() == "none"
    stats.observe("search", "x" * 100)
    stats.observe_history([Message("user", "q")])
    assert stats.recommend() == "clearing"  # 工具输出占大头

    stats = ContextStats()
    stats.observe("small", "x")
    stats.observe_history([Message("user", f"q{i}") for i in range(20)])
    assert stats.recommend() == "compaction"  # 对话长、工具结果小


# --- 压缩提示词与策略配置 ---------------------------------------------------


def test_compact_instructions_cover_research_principles() -> None:
    text = build_compact_instructions(use_case="research")
    for phrase in ("已确认的发现", "已被排除的假设", "未决问题", "尚未满足的诉求"):
        assert phrase in text
    assert "搜索日志" in text  # 明确写出丢弃什么


def test_policy_presets_match_use_cases() -> None:
    research = ContextPolicy.research()
    assert research.clear_trigger == 100_000
    assert "memory_view" in research.exclude_tools
    assert "已确认的发现" in research.compact_instructions

    support = ContextPolicy.support()
    assert support.clear_trigger is None  # 客服场景关掉 Clearing
    assert support.compact_trigger == 120_000
    assert "尚未满足的诉求" in support.compact_instructions


def test_policy_is_frozen_and_exclude_tools_is_tuple() -> None:
    policy = ContextPolicy.research()
    with pytest.raises(FrozenInstanceError):
        policy.clear_keep = 99  # type: ignore[misc]
    assert isinstance(policy.exclude_tools, tuple)


def test_threshold_zero_is_a_valid_trigger() -> None:
    policy = ContextPolicy(clear_trigger=0, compact_trigger=0)
    assert policy.should_clear(0) is True  # 不能把 0 误判成「未配置」
    assert policy.should_compact(0) is True
    assert ContextPolicy(clear_trigger=None).should_clear(10**9) is False
    assert ContextPolicy(compact_trigger=None).should_compact(10**9) is False


def test_policy_as_dict_is_json_serializable() -> None:
    data = ContextPolicy.research().as_dict()
    assert json.loads(json.dumps(data, ensure_ascii=False))["clear_keep"] == 3


# --- 策略化 Clearing -------------------------------------------------------


def test_clearing_protects_excluded_tools() -> None:
    history = _tool_history()
    view, cleared, _ = clear_with_policy(
        history, keep_recent=0, exclude_tools=("memory_view",), clear_at_least=1
    )
    assert cleared == 2
    assert view[1].content == "记忆快照"  # 白名单工具结果原样保留
    assert view[2].content == CLEARED_PLACEHOLDER
    assert view[3].content == CLEARED_PLACEHOLDER
    assert history[2].content == "大段搜索结果 A"  # 原历史没被改


def test_clearing_keeps_recent_results() -> None:
    view, cleared, _ = clear_with_policy(_tool_history(), keep_recent=1, clear_at_least=1)
    assert cleared == 2
    assert view[1].content == CLEARED_PLACEHOLDER
    assert view[2].content == CLEARED_PLACEHOLDER
    assert view[3].content == "大段搜索结果 B"


def test_clear_at_least_skips_small_clears() -> None:
    view, cleared, edits = clear_with_policy(
        _tool_history(), keep_recent=2, clear_at_least=5
    )
    assert cleared == 0
    assert view == _tool_history()
    assert edits[0]["applied"] is False
    assert edits[0]["reason"] == "below_clear_at_least"


def test_applied_edits_records_a_real_clear() -> None:
    _, cleared, edits = clear_with_policy(
        _tool_history(),
        keep_recent=0,
        exclude_tools=("memory_view",),
        clear_at_least=1,
    )
    assert cleared == 2  # 三条 tool 里一条在白名单，剩两条全清
    assert edits[0]["applied"] is True
    assert edits[0]["cleared"] == 2
    assert edits[0]["excluded_tools"] == ["memory_view"]


# --- 组合编排 --------------------------------------------------------------


def test_apply_policy_combines_clearing_and_compaction() -> None:
    policy = ContextPolicy(
        clear_trigger=0,
        clear_keep=0,
        clear_at_least=0,
        compact_trigger=0,
        compact_keep_recent=1,
    )
    view, edits = apply_policy(_tool_history(), policy=policy, summarizer=_summary)
    assert view.cleared == 3
    assert view.compacted >= 1
    assert edits[0]["applied"] is True
    assert view.view_tokens > 0


def test_compaction_output_is_passed_through_untouched() -> None:
    """教案 7.2.7 铁律：压缩产物是机器状态，不做二次编辑。"""
    policy = ContextPolicy(
        clear_trigger=None, compact_trigger=0, compact_keep_recent=1
    )
    view, _ = apply_policy(_tool_history(), policy=policy, summarizer=_summary)
    summary_messages = [m for m in view.messages if "【历史摘要】" in m.content]
    assert len(summary_messages) == 1
    # 摘要器返回的文本原样出现在视图里，只套 compact() 的固定标题。
    # 末尾 1 条原文（搜索结果 B）不进摘要，这是 compact_keep_recent=1 的效果。
    assert "摘要:|记忆快照|大段搜索结果 A" in summary_messages[0].content


def test_apply_policy_with_no_trigger_keeps_history_shape() -> None:
    policy = ContextPolicy(clear_trigger=None, compact_trigger=None)
    view, edits = apply_policy(
        _tool_history(), policy=policy, summarizer=_summary, current_tokens=1
    )
    assert view.messages == _tool_history()
    assert view.cleared == 0 and view.compacted == 0
    assert view.original_tokens == 1 and edits == []


# --- Memory Tool -----------------------------------------------------------


def test_file_store_six_operations_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = FileMemoryStore(Path(tmp) / "memory")
        assert isinstance(store, MemoryStore)  # 结构化接口，无需显式继承
        assert json.loads(store.view(""))["type"] == "dir"
        assert json.loads(store.create("decisions/auth.md", "first\nsecond"))["ok"]
        assert json.loads(store.view("decisions/auth.md"))["content"] == "first\nsecond"
        assert json.loads(store.view(""))["entries"] == ["decisions"]
        assert json.loads(store.str_replace("decisions/auth.md", "first", "FIRST"))["ok"]
        assert json.loads(store.insert("decisions/auth.md", 2, "third"))["lines"] == 3
        assert json.loads(store.rename("decisions/auth.md", "insights/auth.md"))["ok"]
        assert json.loads(store.delete("insights/auth.md"))["ok"]
        assert json.loads(store.view("insights/auth.md"))["type"] == "missing"


def test_file_store_errors_are_structured_observations() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = FileMemoryStore(Path(tmp) / "memory")
        store.create("note.md", "alpha")
        assert json.loads(store.create("note.md", "beta"))["error"] == "already_exists"
        assert (
            json.loads(store.str_replace("note.md", "not-there", "x"))["error"]
            == "pattern_not_found"
        )
        assert json.loads(store.insert("note.md", 99, "x"))["error"] == "bad_line"
        assert json.loads(store.delete("missing.md"))["error"] == "not_found"


def test_path_traversal_is_blocked_on_every_entry() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = FileMemoryStore(Path(tmp) / "memory")
        with pytest.raises(ValueError, match="path_traversal"):
            store.view("../../etc/passwd")
        with pytest.raises(ValueError, match="path_traversal"):
            store.create("../escape.md", "x")
        with pytest.raises(ValueError, match="path_traversal"):
            store.rename("note.md", "../../escape.md")


def test_memory_registry_exposes_six_strict_tools() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        registry = build_memory_registry(Path(tmp) / "memory")
        assert registry.names() == [
            "memory_view",
            "memory_create",
            "memory_str_replace",
            "memory_insert",
            "memory_delete",
            "memory_rename",
        ]
        for schema in registry.schemas():
            assert schema["function"]["strict"] is True
            assert schema["function"]["parameters"]["additionalProperties"] is False


def test_memory_tools_dispatch_through_registry() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        registry = build_memory_registry(Path(tmp) / "memory")
        created = json.loads(
            registry.dispatch(
                ToolCall("c1", "memory_create", {"path": "p.md", "content": "hello"})
            )
        )
        assert created["ok"] is True
        read = json.loads(
            registry.dispatch(ToolCall("c2", "memory_view", {"path": "p.md"}))
        )
        assert read["content"] == "hello"


def test_traversal_via_tool_becomes_observation_not_crash() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        registry = build_memory_registry(Path(tmp) / "memory")
        result = json.loads(
            registry.dispatch(
                ToolCall("c1", "memory_view", {"path": "../../etc/passwd"})
            )
        )
        assert result["ok"] is False
        assert "path_traversal" in result["message"]


def test_memory_system_prompt_guides_look_first() -> None:
    prompt = memory_system_prompt()
    assert "memory_view" in prompt
    assert "重置" in prompt  # 提醒模型上下文可能丢失，必须写出去
