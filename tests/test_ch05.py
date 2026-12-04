"""第 05 章验收：上下文预算 / Clearing / Compaction / 前缀审计 / Loop 接入。

核心断言：所有裁剪都发生在"发给模型的视图"上，原 history 永远单向生长——
这是第 02 章不变量 1，本章所有优化都不许推翻它。
"""

from __future__ import annotations

from dataclasses import replace

from agentlab.kernel.context import (
    CLEARED_PLACEHOLDER,
    ContextWindow,
    analyze_context,
    audit_prefix,
    clear_tool_results,
    compact,
    estimate_tokens,
    split_prefix_suffix,
)
from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import MockChatModel
from agentlab.kernel.protocol import Message, ToolCall
from agentlab.kernel.tool import build_default_registry


def _history_with_tools() -> list[Message]:
    """造一段含 3 条工具结果的历史：user → (assistant 调用 + tool 观察) ×3。"""
    messages = [Message("user", "查一下")]
    for i in range(3):
        messages.append(
            Message("assistant", "", tool_calls=[ToolCall(f"c{i}", "get_time", {})])
        )
        messages.append(Message("tool", f"第{i}条很长的工具结果" * 20, tool_call_id=f"c{i}"))
    return messages


# ---- 1. token 估算 ----
def test_estimate_tokens_chinese_and_ascii() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好世界") == 4  # 中文一字一 token
    assert estimate_tokens("abcd") == 1  # 4 字符一 token
    assert estimate_tokens("abcde") == 2  # 上取整


# ---- 2. 五类构成统计 ----
def test_analyze_context_breaking_down() -> None:
    history = [Message("system", "你是助手"), Message("user", "计算 1+2")]
    tools = [{"type": "function", "name": "calculator"}]
    examples = [Message("user", "示例")]
    external = [Message("tool", "检索到的文档")]
    breakdown = analyze_context(history, tools, examples=examples, external=external)

    assert breakdown.system > 0
    assert breakdown.tools > 0
    assert breakdown.examples > 0
    assert breakdown.external > 0
    assert breakdown.history > 0
    assert breakdown.total == (
        breakdown.system
        + breakdown.tools
        + breakdown.examples
        + breakdown.history
        + breakdown.external
    )
    ratios = breakdown.ratios()
    assert abs(sum(ratios.values()) - 1.0) < 1e-9


def test_analyze_context_empty_is_zero() -> None:
    assert analyze_context([], []).ratios()["system"] == 0.0


# ---- 3. Tool Clearing ----
def test_clear_keeps_recent_and_replaces_old() -> None:
    history = _history_with_tools()
    view, cleared = clear_tool_results(history, keep_recent=1)

    assert cleared == 2  # 3 条结果只留最近 1 条
    assert len(view) == len(history)  # 消息条数不变（协议不破）
    assert view[2].content == CLEARED_PLACEHOLDER
    assert view[4].content == CLEARED_PLACEHOLDER
    assert view[6].content != CLEARED_PLACEHOLDER  # 最近那条保留原文
    # assistant 的 tool_calls 消息一条没动 → tool_call_id 配对仍完整
    assert view[1].tool_calls == history[1].tool_calls


def test_clear_does_not_mutate_original_history() -> None:
    history = _history_with_tools()
    original_content = history[2].content
    clear_tool_results(history, keep_recent=0)
    assert history[2].content == original_content  # 原 history 一个字没改
    assert history[2].content != CLEARED_PLACEHOLDER


def test_clear_preserves_tool_call_id() -> None:
    history = [Message("tool", "很长的观察结果" * 50, tool_call_id="call_1")]
    view, cleared = clear_tool_results(history, keep_recent=0)
    assert cleared == 1
    assert view[0].tool_call_id == "call_1"  # 占位消息仍带着 id，配对不丢


# ---- 4. Compaction ----
def test_compact_summarizes_middle_keeps_ends() -> None:
    history = [
        Message("system", "稳定前缀"),
        Message("user", "第一个问题"),
        Message("assistant", "中间回答"),
        Message("tool", "工具结果"),
        Message("user", "最后一个问题"),
    ]
    seen: list[list[Message]] = []

    def summarizer(messages: list[Message]) -> str:
        seen.append(messages)
        return "摘要：做过一些事"

    view, compacted = compact(
        history, summarizer=summarizer, keep_recent=1, protected_prefix=1
    )

    assert compacted == 3  # 中间 3 条被压
    assert view[0].content == "稳定前缀"  # 前缀没动
    assert view[1].role == "system" and "摘要" in view[1].content
    assert view[-1].content == "最后一个问题"  # 尾部没动
    assert len(seen[0]) == 3  # 摘要器收到的正是被压的那段


def test_compact_noop_when_nothing_to_compress() -> None:
    history = [Message("user", "一句话")]
    view, compacted = compact(history, summarizer=lambda _: "不该被调用")
    assert compacted == 0
    assert view == history


def test_rule_summarizer_keeps_last_goal() -> None:
    window = ContextWindow(keep_recent=1, compact_after=2)
    history = [
        Message("user", "最初目标"),
        Message("assistant", "回答"),
        Message("user", "最近的关键目标"),
        Message("tool", "结果"),
    ]
    view = window.prepare(history)
    assert view.compacted >= 1
    assert any("最近的关键目标" in m.content for m in view.messages)


# ---- 5. ContextWindow.prepare ----
def test_prepare_saves_tokens_and_reports() -> None:
    window = ContextWindow(keep_recent=1)
    history = _history_with_tools()
    view = window.prepare(history)

    assert view.cleared == 2
    assert view.compacted == 0  # 默认不压缩
    assert view.original_tokens > view.view_tokens
    assert view.saved_tokens == view.original_tokens - view.view_tokens


def test_prepare_does_not_mutate_history() -> None:
    history = _history_with_tools()
    snapshot = [replace(m) for m in history]
    ContextWindow(keep_recent=0).prepare(history)
    assert [m.content for m in history] == [m.content for m in snapshot]


# ---- 6. 缓存前缀切分 ----
def test_split_prefix_suffix() -> None:
    messages = [
        Message("system", "指令"),
        Message("user", "示例"),
        Message("user", "当前问题"),
        Message("tool", "结果"),
    ]
    prefix, suffix = split_prefix_suffix(messages, prefix_len=2)
    assert len(prefix) == 2 and all(m.role in ("system", "user") for m in prefix)
    assert len(suffix) == 2
    assert prefix[0].content == "指令"


# ---- 7. prefix 审计 ----
def test_audit_prefix_detects_object_and_dict() -> None:
    class Transform:
        type = "prefix_mismatch"

    assert audit_prefix(None) is False
    assert audit_prefix([]) is False
    assert audit_prefix([Transform()]) is True
    assert audit_prefix([{"type": "prefix_mismatch"}]) is True
    assert audit_prefix([{"type": "normal"}]) is False


# ---- 8. Loop 接入 ----
def test_loop_with_context_emits_events_and_keeps_answers() -> None:
    events: list[str] = []

    def log(event: str, payload: dict[str, object]) -> None:
        events.append(event)

    loop = AgentLoop(
        model=MockChatModel(),
        tools=build_default_registry(),
        on_event=log,
        context=ContextWindow(keep_recent=1),
    )
    answer = loop.run("现在几点？")

    assert "context_prepared" in events
    assert "tool_result" in events
    assert "final" in events
    assert "执行结果" in answer  # 裁剪没改变最终回答


def test_loop_without_context_keeps_ch02_behavior() -> None:
    """不配 context 时绝不发 context_prepared 事件，行为与第 04 章一致。"""
    events: list[str] = []
    loop = AgentLoop(
        model=MockChatModel(),
        tools=build_default_registry(),
        on_event=lambda e, p: events.append(e),
    )
    loop.run("计算 (1+2)*3")
    assert "context_prepared" not in events
    assert "final" in events
