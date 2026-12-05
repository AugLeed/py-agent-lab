"""第 06 章验收：Trimming / 摘要 Prompt / 模型摘要 / 组合策略 / 持久化 / Loop 接入。

核心断言：会话记忆是有状态的（摘要会累积、游标会前移），但真实 history 仍然
只 append——第 02 章不变量 1 到第 06 章一个字都没破。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agentlab.kernel.context import ContextProvider, ContextView
from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.memory import (
    DEFAULT_SUMMARY_SECTIONS,
    LlmSummarizer,
    MemorySession,
    build_summary_prompt,
    message_from_dict,
    message_to_dict,
    rule_memory_summarizer,
    trim,
)
from agentlab.kernel.model import ChatModel
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall
from agentlab.kernel.tool import build_default_registry


def _turns(n: int) -> list[Message]:
    """造 n 轮对话：每轮一条 user + 一条 assistant，方便数轮次。"""
    messages: list[Message] = []
    for i in range(n):
        messages.append(Message("user", f"问题{i}"))
        messages.append(Message("assistant", f"回答{i}"))
    return messages


class RecordingModel(ChatModel):
    """记录调用的模型桩：验证摘要器确实额外调了一次模型，且没带工具。"""

    def __init__(self) -> None:
        self.messages: list[Message] = []
        self.tools: list[dict[str, Any]] | None = None

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        self.messages = messages
        self.tools = tools
        return ChatResponse(Message("assistant", "模型生成的摘要"))


# ---- 1. Trimming ----
def test_trim_keeps_recent_turns_with_full_round() -> None:
    history = [Message("system", "指令"), *_turns(4)]
    view, dropped = trim(history, max_turns=2, protected_prefix=1)

    # 用户消息在原始下标 1/3/5/7；倒数第 2 条是 5，所以从 5 开始整轮保留。
    assert [m.content for m in view] == ["指令", "问题2", "回答2", "问题3", "回答3"]
    assert dropped == 4  # 正文前 4 条被丢


def test_trim_returns_copy_when_turns_not_enough() -> None:
    history = _turns(2)
    view, dropped = trim(history, max_turns=5)
    assert view == history
    assert view is not history  # 返回的始终是副本
    assert dropped == 0


def test_trim_does_not_mutate_original() -> None:
    history = _turns(3)
    before = [m.content for m in history]
    trim(history, max_turns=1)
    assert [m.content for m in history] == before


def test_trim_rejects_zero_turns() -> None:
    with pytest.raises(ValueError, match="max_turns"):
        trim(_turns(2), max_turns=0)


# ---- 2. 摘要 Prompt（教案 6.3.5） ----
def test_build_summary_prompt_contains_sections_and_rules() -> None:
    fold = [Message("user", "订单 O1 未发货"), Message("tool", "查询：仓库缺货")]
    prompt = build_summary_prompt(old_summary="旧：客户很急", fold=fold, use_case="电商客服")

    assert "资深电商客服专家" in prompt  # 用例特定性
    assert all(section in prompt for section in DEFAULT_SUMMARY_SECTIONS[:3])  # 分块组织
    assert "旧：客户很急" in prompt  # 旧摘要要带进来
    assert "订单 O1 未发货" in prompt  # 新增对话要带进来
    assert "矛盾检查" in prompt
    assert "Superseded:" in prompt  # 时间流
    assert "UNVERIFIED" in prompt  # 幻觉控制
    assert "工具表现" in prompt  # 工具性能洞察


def test_build_summary_prompt_accepts_custom_sections() -> None:
    prompt = build_summary_prompt(sections=["根因", "修复计划"], use_case="编码")
    assert "- 根因" in prompt and "- 修复计划" in prompt
    assert "Product & Environment" not in prompt  # 自定义章节替换了默认结构


# ---- 3. 规则摘要器 ----
def test_rule_summarizer_merges_old_summary_and_new_fold() -> None:
    old = "旧摘要：锁定订单 O1"
    fold = [Message("user", "为什么失败"), Message("tool", "错误码 E7")]
    summary = rule_memory_summarizer(old, fold)

    assert old in summary  # 旧摘要没丢
    assert "里程碑：折叠 2 条" in summary
    assert "用户目标：为什么失败" in summary
    assert "工具表现：本段有 1 条观察结果" in summary
    assert "UNVERIFIED" in summary  # 幻觉控制：不确定项显式标注


# ---- 4. 模型摘要器（教案 6.3.3） ----
def test_llm_summarizer_calls_model_once_without_tools() -> None:
    model = RecordingModel()
    summarizer = LlmSummarizer(model=model, use_case="编码")

    result = summarizer("旧摘要", [Message("user", "问题")])

    assert result == "模型生成的摘要"
    assert len(model.messages) == 1  # 折叠 = 一次额外模型调用
    assert "资深编码专家" in model.messages[0].content
    assert model.tools == []  # 摘要阶段不许再发起工具调用


def test_session_with_llm_summarizer_folds_via_model() -> None:
    model = RecordingModel()
    session = MemorySession(max_recent=2, summarizer=LlmSummarizer(model=model))
    for message in _turns(3):
        session.add(message)

    session.context()
    assert session.summary == "模型生成的摘要"
    assert model.messages  # 确实调用了模型，而不是走规则摘要器


# ---- 5. MemorySession 的状态演化 ----
def test_add_only_appends_without_folding() -> None:
    session = MemorySession(max_recent=2)
    session.add(Message("user", "问题"))

    assert len(session.history) == 1
    assert session.summary == ""
    assert session.folded_count == 0
    assert session.fold_count == 0


def test_context_folds_old_messages_and_keeps_recent() -> None:
    session = MemorySession(max_recent=2)
    for message in _turns(3):
        session.add(message)

    view = session.context()
    assert session.folded_count == 4  # 6 条里折掉前 4 条
    assert session.summary  # 摘要非空
    assert len(view) == 3  # 摘要 + 最近 2 条
    assert view[0].role == "system" and "[早段摘要]" in view[0].content
    assert view[1].content == "问题2"
    assert view[2].content == "回答2"
    assert len(session.history) == 6  # 真实历史一条没少


def test_context_does_not_fold_within_window() -> None:
    session = MemorySession(max_recent=8)
    for message in _turns(2):
        session.add(message)

    view = session.context()
    assert view == session.history
    assert session.summary == ""
    assert session.folded_count == 0


def test_context_does_not_summarize_same_messages_twice() -> None:
    calls: list[list[Message]] = []

    def spy(old_summary: str, fold: list[Message]) -> str:
        calls.append(list(fold))
        return "摘要"

    session = MemorySession(max_recent=2, summarizer=spy)
    for message in _turns(3):
        session.add(message)

    session.context()
    assert len(calls) == 1
    session.context()  # 第二次不应重复折同一批
    assert len(calls) == 1


def test_fold_milestone_labels_summary() -> None:
    session = MemorySession(max_recent=8)
    for message in _turns(2):
        session.add(message)

    folded = session.fold_milestone("锁定根因")
    assert folded == 4
    assert session.folded_count == 4
    assert "里程碑[锁定根因]" in session.summary
    # 里程碑之后，视图里只剩摘要消息。
    assert all("[早段摘要]" in m.content for m in session.context())


def test_fold_milestone_noop_when_empty() -> None:
    assert MemorySession().fold_milestone("没有内容") == 0


# ---- 6. prepare / 协议 / Loop 接入 ----
def test_prepare_returns_context_view_with_protected_prefix() -> None:
    session = MemorySession(max_recent=2, protected_prefix=1)
    history = [Message("system", "指令"), *_turns(3)]

    view = session.prepare(history, protected_prefix=1)
    assert isinstance(view, ContextView)
    assert view.messages[0].content == "指令"  # 静态前缀仍在最前
    assert view.compacted > 0
    assert view.original_tokens > 0 and view.view_tokens > 0
    assert len(history) == 7  # 原 history 没被改


def test_memory_session_satisfies_context_provider() -> None:
    assert isinstance(MemorySession(), ContextProvider)


def test_loop_accepts_memory_session_as_context() -> None:
    events: list[str] = []
    loop = AgentLoop(
        model=RecordingModel(),
        tools=build_default_registry(),
        on_event=lambda event, payload: events.append(event),
        context=MemorySession(max_recent=3),
    )
    answer = loop.run("现在几点？")

    assert "context_prepared" in events
    assert "final" in events
    assert answer == "模型生成的摘要"  # 换了 context 实现，回答由模型桩决定


# ---- 7. 消息序列化与持久化 ----
def test_message_dict_roundtrip() -> None:
    message = Message(
        "assistant", "", tool_calls=[ToolCall("c1", "calculator", {"expr": "1+2"})]
    )
    assert message_from_dict(message_to_dict(message)) == message


def test_save_and_load_json_roundtrip() -> None:
    session = MemorySession(max_recent=3, keep_recent=1)
    session.add(Message("assistant", "", tool_calls=[ToolCall("c1", "get_time", {"tz": "UTC"})]))
    session.add(Message("tool", "结果", tool_call_id="c1"))
    for message in _turns(3):
        session.add(message)
    session.context()  # 触发一次折叠，让 summary / folded_count 都非默认值

    # 用标准库临时目录，不依赖 pytest 的 tmp_path fixture，换环境也不会因目录残留失败。
    with tempfile.TemporaryDirectory() as tmp:
        path = session.save_json(Path(tmp) / "session.json")
        loaded = MemorySession.load_json(path)

    assert loaded.history == session.history
    assert loaded.summary == session.summary
    assert loaded.folded_count == session.folded_count
    assert loaded.fold_count == session.fold_count
    assert loaded.max_recent == 3 and loaded.keep_recent == 1
    assert loaded.history[0].tool_calls[0].name == "get_time"
    assert loaded.history[1].tool_call_id == "c1"


def test_json_file_keeps_unicode_and_timestamp() -> None:
    session = MemorySession()
    session.add(Message("user", "中文问题"))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.json"
        session.save_json(path)
        raw = path.read_text(encoding="utf-8")

    data = json.loads(raw)
    assert "中文问题" in raw  # ensure_ascii=False：没变成 \u4e2d
    assert data["version"] == 1
    assert "T" in data["saved_at"]  # ISO 8601 时间戳，UTC
