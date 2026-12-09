"""第 10 章验收：子代理隔离 + 并发编排 + 递归防护 + Harness 跨窗口续作。

全部用假模型（含一个带可控延迟的并发模型桩），不联网、不需要 API Key。
测试仍用临时目录——这是测试隔离的要求，与演示用的 doc/ 无关。
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import ChatModel, MockChatModel
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall
from agentlab.kernel.subagent import (
    MAX_DEPTH,
    MAX_SUMMARY_CHARS,
    Feature,
    FeatureList,
    HarnessSession,
    ProgressLog,
    RecursionLimitError,
    SubagentError,
    SubagentRunner,
    SubagentSpec,
    build_delegation_registry,
    condense,
)
from agentlab.kernel.tool import ToolRegistry


def make_spec(name: str = "researcher", **kwargs: Any) -> SubagentSpec:
    """快速造一个子代理规格；工具集默认是空注册表（避免依赖具体工具）。"""
    defaults: dict[str, Any] = {
        "name": name,
        "system": f"你是 {name}，只回结论",
        "tools": ToolRegistry(),
        "max_steps": 4,
    }
    defaults.update(kwargs)
    return SubagentSpec(**defaults)


class ScriptedModel(ChatModel):
    """按预定回答序列返回的模型，用来验证 fork 快照与摘要。"""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.seen: list[list[Message]] = []

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        self.seen.append(list(messages))  # 复制一份，防止 Loop 后续 append 影响快照
        return ChatResponse(Message("assistant", self.answer))


class SlowModel(ChatModel):
    """带固定延迟的模型桩：让并发任务真正重叠，验证 max_concurrent 生效。"""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(self.delay)
        with self.lock:
            self.running -= 1
        return ChatResponse(Message("assistant", f"回答：{messages[-1].content}"))


# ---- 摘要压缩 ----


def test_condense_truncates_and_reports_flag() -> None:
    text = "甲" * MAX_SUMMARY_CHARS
    short, truncated = condense(text)
    assert truncated is False and short == text
    long, truncated = condense(text + "多出来的")
    assert truncated is True
    assert len(long) <= MAX_SUMMARY_CHARS + len(" …（已截断）")
    assert "已截断" in long


# ---- spawn / fork 与上下文隔离 ----


def test_spawn_uses_independent_window_and_returns_only_summary() -> None:
    model = ScriptedModel("研究结论：A 方案更好")
    runner = SubagentRunner(model=model)
    spec = make_spec(tools=ToolRegistry())

    result = runner.spawn(spec, "比较 A 与 B，只回结论")

    assert result.summary == "研究结论：A 方案更好"
    assert result.error is None
    assert result.depth == 0
    assert result.truncated is False
    # 子窗口只有 [system, user]，没有父窗口的任何消息。
    assert [m.role for m in model.seen[0]] == ["system", "user"]
    assert "只回结论" in model.seen[0][0].content  # system 是子代理自己的
    assert model.seen[0][-1].content == "比较 A 与 B，只回结论"


def test_fork_inherits_snapshot_but_does_not_share_list() -> None:
    model = ScriptedModel("继承后的结论")
    runner = SubagentRunner(model=model)
    parent = [Message("user", "前情"),
              Message("assistant", "前文答"),
              Message("tool", "大段观察")]
    snapshot = list(parent)

    result = runner.fork(make_spec(), "接着分析", inherited=parent)

    assert result.summary == "继承后的结论"
    roles = [m.role for m in model.seen[0]]
    # PromptLayer 产出 [system, ...inherited, user]；继承消息进的是静态前缀。
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert "前情" in model.seen[0][1].content
    # 关键：fork 不修改父列表（tuple 快照），父子历史从此分叉。
    assert parent == snapshot


def test_fork_emits_inherited_token_count() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    runner = SubagentRunner(
        model=ScriptedModel("结论"), on_event=lambda event, payload: events.append((event, payload))
    )
    runner.fork(make_spec(), "任务", inherited=[Message("user", "这是一段父窗口快照")])
    started = [p for e, p in events if e == "subagent_started"]
    assert len(started) == 1
    assert started[0]["inherited_tokens"] > 0


def test_spawn_has_zero_inherited_tokens() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    runner = SubagentRunner(
        model=ScriptedModel("结论"), on_event=lambda event, payload: events.append((event, payload))
    )
    runner.spawn(make_spec(), "任务")
    started = [p for e, p in events if e == "subagent_started"]
    assert started[0]["inherited_tokens"] == 0


def test_main_loop_never_sees_child_tool_observations() -> None:
    """child 的工具往返属于它自己的窗口，不该出现在主 Agent 发给模型的消息里。"""
    child_model = MockChatModel()

    class DelegatingModel(ChatModel):
        """主模型：看到工具结果后收尾；否则发一次委派。"""

        def __init__(self) -> None:
            self.seen: list[list[Message]] = []

        def chat(
            self, messages: list[Message], tools: list[dict[str, Any]] | None = None
        ) -> ChatResponse:
            self.seen.append(list(messages))
            if messages[-1].role == "tool":
                return ChatResponse(Message("assistant", "汇总完成"))
            return ChatResponse(
                Message(
                    "assistant",
                    "",
                    tool_calls=[ToolCall("c1", "delegate_researcher", {"task": "去调研"})],
                ),
                finish_reason="tool_calls",
            )

    main_model = DelegatingModel()
    runner = SubagentRunner(model=child_model)
    registry = build_delegation_registry(
        runner, [make_spec("researcher", tools=ToolRegistry())]
    )
    AgentLoop(model=main_model, tools=registry).run("开始调研")
    for messages in main_model.seen:
        assert all(m.role != "tool" or "执行结果" not in m.content for m in messages)
        # 主窗口只收到一条委派观察，内容是子代理摘要，不是子代理的完整历史。
    assert '"summary"' in main_model.seen[-1][-1].content


# ---- 递归防护与并发 ----


def test_recursion_limit_rejects_deep_spawn() -> None:
    runner = SubagentRunner(model=ScriptedModel("结论"), max_depth=MAX_DEPTH)
    with pytest.raises(RecursionLimitError) as exc:
        runner.spawn(make_spec(), "任务", depth=MAX_DEPTH)
    assert exc.value.code == "recursion_limit"
    assert str(MAX_DEPTH) in exc.value.message


def test_recursion_limit_is_configurable() -> None:
    runner = SubagentRunner(model=ScriptedModel("结论"), max_depth=3)
    result = runner.spawn(make_spec(), "任务", depth=2)
    assert result.depth == 2
    with pytest.raises(RecursionLimitError):
        runner.spawn(make_spec(), "任务", depth=3)


def test_run_many_respects_concurrency_limit() -> None:
    model = SlowModel(delay=0.05)
    runner = SubagentRunner(model=model, max_concurrent=2)
    spec = make_spec()
    jobs = [(spec, f"任务 {i}") for i in range(6)]

    results = runner.run_many(jobs)

    assert len(results) == 6
    assert [r.summary for r in results] == [f"回答：任务 {i}" for i in range(6)]
    assert model.peak <= 2, f"并发峰值 {model.peak} 超过了上限 2"
    assert runner.peak_concurrency <= 2
    assert runner.peak_concurrency >= 2, "并发没有真正发生，测试桩失去意义"


def test_run_many_with_override_concurrency() -> None:
    model = SlowModel(delay=0.03)
    runner = SubagentRunner(model=model, max_concurrent=3)
    jobs = [(make_spec(), f"T{i}") for i in range(4)]
    runner.run_many(jobs, max_concurrent=1)
    assert model.peak == 1  # 覆盖为 1 后必须串行


def test_run_many_rejects_bad_concurrency_and_empty_jobs() -> None:
    runner = SubagentRunner(model=ScriptedModel("结论"))
    assert runner.run_many([]) == []
    with pytest.raises(SubagentError) as exc:
        runner.run_many([(make_spec(), "任务")], max_concurrent=0)
    assert exc.value.code == "bad_concurrency"


# ---- 委派工具 ----


def test_delegation_registry_names_and_schema() -> None:
    runner = SubagentRunner(model=ScriptedModel("结论"))
    registry = build_delegation_registry(runner, [make_spec("a"), make_spec("b")])
    assert registry.names() == ["delegate_a", "delegate_b"]
    schema = registry.schemas()[0]["function"]
    assert schema["name"] == "delegate_a"
    assert schema["parameters"]["required"] == ["task"]


def test_delegation_tool_returns_structured_summary() -> None:
    runner = SubagentRunner(model=ScriptedModel("调研结论"))
    registry = build_delegation_registry(runner, [make_spec("researcher")])
    raw = registry.dispatch(ToolCall("c1", "delegate_researcher", {"task": "去调研"}))
    assert '"ok": true' in raw
    assert "调研结论" in raw
    assert '"agent": "researcher"' in raw


def test_delegation_tool_rejects_empty_task() -> None:
    registry = build_delegation_registry(SubagentRunner(model=ScriptedModel("x")), [make_spec()])
    raw = registry.dispatch(ToolCall("c1", "delegate_researcher", {"task": "  "}))
    assert '"ok": false' in raw and "missing_task" in raw


def test_delegation_handler_binds_each_spec() -> None:
    """验证没有闭包 late-binding：两个工具各自派给自己的子代理。"""
    runner = SubagentRunner(model=ScriptedModel("结论"))
    registry = build_delegation_registry(runner, [make_spec("alpha"), make_spec("beta")])
    a = registry.dispatch(ToolCall("c1", "delegate_alpha", {"task": "t"}))
    b = registry.dispatch(ToolCall("c2", "delegate_beta", {"task": "t"}))
    assert '"agent": "alpha"' in a
    assert '"agent": "beta"' in b


def test_delegation_tool_surfaces_recursion_error() -> None:
    """子代理若在深层被委派，错误应变成结构化观察而不是炸掉主循环。"""
    runner = SubagentRunner(model=ScriptedModel("结论"), max_depth=1)
    registry = build_delegation_registry(runner, [make_spec()])

    # 子代理内部再委派时会带 depth=1；max_depth=1 下应被递归防护拦住，
    # 并由委派工具转成结构化 error_result，而不是把异常抛给主循环。
    original_spawn = runner.spawn

    def spawn_at_depth_one(spec: SubagentSpec, task: str, *, depth: int = 0) -> Any:
        return original_spawn(spec, task, depth=1)

    runner.spawn = spawn_at_depth_one  # type: ignore[method-assign]
    raw = registry.dispatch(ToolCall("c1", "delegate_researcher", {"task": "去调研"}))
    assert '"ok": false' in raw and "recursion_limit" in raw


def test_subagent_failure_becomes_result_not_exception() -> None:
    class BrokenModel(ChatModel):
        def chat(
            self, messages: list[Message], tools: list[dict[str, Any]] | None = None
        ) -> ChatResponse:
            raise RuntimeError("模型炸了")

    runner = SubagentRunner(model=BrokenModel())
    result = runner.spawn(make_spec(), "任务")
    assert result.error == "child_failed"
    assert "模型炸了" in result.summary
    assert result.tokens == 0


# ---- Harness：跨窗口续作 ----


@pytest.fixture
def harness_root() -> Any:
    """每例一套干净工作区：功能清单 + 进度日志 + 启动脚本。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "feature_list.json").write_text(
            '{"version":1,"features":['
            '{"id":"F1","description":"实现登录","passes":false},'
            '{"id":"F2","description":"实现导出","passes":false}]}',
            encoding="utf-8",
        )
        (root / "progress.txt").write_text("", encoding="utf-8")
        (root / "init.sh").write_text("#!/bin/sh\necho ready\n", encoding="utf-8")
        yield root


def test_feature_list_load_save_roundtrip(harness_root: Path) -> None:
    features = FeatureList.load(harness_root / "feature_list.json")
    assert len(features.features) == 2
    assert features.next_pending() == Feature("F1", "实现登录", False)
    assert features.all_done() is False
    features.mark_passed("F1")
    features.save()
    reloaded = FeatureList.load(harness_root / "feature_list.json")
    assert reloaded.features[0].passes is True
    assert reloaded.features[1].passes is False
    assert reloaded.next_pending() == Feature("F2", "实现导出", False)


def test_mark_passed_only_changes_passes(harness_root: Path) -> None:
    features = FeatureList.load(harness_root / "feature_list.json")
    before = features.features[0]
    features.mark_passed("F1")
    after = features.features[0]
    assert before is not after  # frozen → 生成了新对象
    assert before.description == after.description
    assert before.id == after.id
    assert before.passes is False and after.passes is True


def test_mark_passed_is_idempotent_and_rejects_unknown(harness_root: Path) -> None:
    features = FeatureList.load(harness_root / "feature_list.json")
    assert features.mark_passed("F1") is True
    assert features.mark_passed("F1") is False
    with pytest.raises(KeyError):
        features.mark_passed("F999")


def test_empty_feature_list_is_not_done() -> None:
    assert FeatureList(path=Path("x.json"), features=[]).all_done() is False


def test_progress_log_append_and_tail(harness_root: Path) -> None:
    log = ProgressLog(harness_root / "progress.txt")
    assert log.append("第一班完成 F1") == "[1] 第一班完成 F1"
    log.append("第二班开始 F2")
    assert log.tail(1) == ["[2] 第二班开始 F2"]
    assert len(log.tail()) == 2
    log.clear()
    assert log.tail() == []


def test_harness_onboard_gives_fixed_checklist(harness_root: Path) -> None:
    session = HarnessSession.open(harness_root)
    state = session.onboard()
    assert state["cwd"] == str(harness_root.resolve())
    assert state["next_feature"]["id"] == "F1"
    assert state["pending"] == 2
    assert state["init_script"] is not None and "echo ready" in state["init_script"]
    assert state["recent_progress"] == []


def test_harness_refuses_premature_victory(harness_root: Path) -> None:
    session = HarnessSession.open(harness_root)
    verdict = session.finish()
    assert verdict["ok"] is False
    assert verdict["error"] == "premature_victory"
    assert verdict["pending"] == ["F1", "F2"]


def test_harness_completes_one_feature_at_a_time(harness_root: Path) -> None:
    session = HarnessSession.open(harness_root)
    first = session.complete_feature("F1", "登录已端到端测试")
    assert first == {"ok": True, "feature": "F1", "remaining": 1}
    assert session.onboard()["next_feature"]["id"] == "F2"
    assert "F1 完成" in session.progress.tail()[-1]
    second = session.complete_feature("F2", "导出已验收")
    assert second["remaining"] == 0
    assert session.finish()["ok"] is True


def test_harness_complete_rejects_bad_ids(harness_root: Path) -> None:
    session = HarnessSession.open(harness_root)
    assert session.complete_feature("F999", "瞎写")["error"] == "unknown_feature"
    session.complete_feature("F1", "做了")
    assert session.complete_feature("F1", "重复")["error"] == "already_passed"
    assert len(session.progress.tail()) == 1  # 失败的调用没有污染进度日志


def test_harness_onboard_without_init_script() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "feature_list.json").write_text(
            '{"version":1,"features":[{"id":"F1","description":"x","passes":false}]}',
            encoding="utf-8",
        )
        session = HarnessSession.open(root)
        assert session.onboard()["init_script"] is None
