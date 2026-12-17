"""第 12 章验收：性能与部署 + 评测体系。

全部用假模型与 tempfile，不联网、不需要 API Key。
测试用临时目录是隔离要求，与演示用的 doc/ 无关（沿用 ch10/ch11 约定）。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agentlab.kernel.context import ContextWindow
from agentlab.kernel.evaluation import (
    DEFAULT_VARIANTS,
    AssertionJudge,
    EvalCase,
    EvalReport,
    EvalRow,
    EvalRunner,
    InfraConfig,
    Judge,
    LlmJudge,
    RunOutcome,
    Variant,
    VariantConfig,
    agent_adapter,
    build_context,
    compare_infra,
    read_table,
    sample_dataset,
)
from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.memory import MemorySession
from agentlab.kernel.model import ChatModel
from agentlab.kernel.performance import (
    Meter,
    MeteringModel,
    MisalignmentError,
    ModelRouter,
    Price,
    ProgrammaticTool,
    ReasoningConfig,
    RetryPolicy,
    SafetyMonitor,
    ServerOverloadedError,
    SlowDownError,
    Task,
    build_default_router,
    build_ptcc_registry,
    cache_boundary,
    classify_status,
    deployment_checklist,
    effort_for,
    preflight_audit,
    ptcc_decision,
    strip_sampling,
    text_summary,
)
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall
from agentlab.kernel.tool import build_default_registry

# ---------------------------------------------------------------------------
# 测试桩
# ---------------------------------------------------------------------------


class _UsageModel(ChatModel):
    """假模型：返回固定回答，usage 与 input_transformations 可配。"""

    def __init__(
        self,
        answer: str = "done",
        usage: dict[str, int] | None = None,
        transformations: list[dict[str, Any]] | None = None,
    ) -> None:
        self.answer = answer
        self.usage = usage or {}
        self.transformations = transformations or []
        self.calls: list[list[Message]] = []

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        self.calls.append(messages)
        return ChatResponse(
            Message("assistant", self.answer),
            usage=self.usage,
            input_transformations=self.transformations,
        )


# ---------------------------------------------------------------------------
# 1) 模型路由与 effort（教案 12.2 / 12.3）
# ---------------------------------------------------------------------------


def test_router_picks_by_kind() -> None:
    router = build_default_router()
    assert router.pick(Task("classify")).model == "luna"
    assert router.pick(Task("code")).effort == "high"
    assert router.pick(Task("research")).model == "astra"
    assert router.pick(Task("general")).model == "sol"


def test_router_first_match_wins() -> None:
    """规则是数据：谓词从上到下，第一条命中即短路。"""
    router = ModelRouter(
        rules=[
            (lambda t: t.kind in ("classify", "code"), ModelRouter.default),
        ],
    )
    assert router.pick(Task("classify")).model == "mid"


def test_reasoning_config_request_and_update() -> None:
    config = ReasoningConfig(effort="xhigh", mode="pro", verbosity="low")
    request = config.as_request()
    assert request["reasoning"] == {"effort": "xhigh", "mode": "pro"}
    assert request["text"] == {"verbosity": "low"}
    # 中途改 effort 用 input 项，不改请求级配置（保住缓存前缀）
    assert config.configuration_update() == {
        "type": "configuration_update",
        "reasoning": {"effort": "xhigh"},
    }


def test_strip_sampling_does_not_mutate_input() -> None:
    params = {"temperature": 0.7, "top_p": 0.9, "max_tokens": 100}
    result = strip_sampling(params)
    assert result == {"max_tokens": 100}
    assert params["temperature"] == 0.7  # 返回新 dict，入参不动


def test_effort_for_task_uses_router() -> None:
    assert effort_for(Task("classify")).effort == "low"
    assert effort_for(Task("research")).effort == "xhigh"


# ---------------------------------------------------------------------------
# 2) PTCC（教案 12.4）
# ---------------------------------------------------------------------------


def test_ptcc_decision_threshold() -> None:
    assert ptcc_decision(100) == "inline"
    assert ptcc_decision(5000) == "programmatic"
    assert ptcc_decision(5000, threshold=10000) == "inline"


def test_text_summary_shape() -> None:
    summary = text_summary("line1\nline2\n" + "x" * 3000, head_chars=10)
    assert summary["lines"] == 3
    assert summary["head"] == "line1\nline"  # 恰好 head_chars=10 个字符
    assert summary["truncated"] is True
    assert summary["bytes"] > 3000


def test_programmatic_tool_model_never_sees_full_output() -> None:
    full = "HEAD " + "x" * 9000 + " SECRET_TAIL"
    tool = ProgrammaticTool(
        name="fetch",
        description="取大结果，只回摘要",
        parameters={"type": "object", "properties": {}},
        producer=lambda _args: full,
        summarizer=lambda text: text_summary(text, head_chars=100),
    )
    observation = tool.run({})
    assert '"ok": true' in observation
    assert "SECRET_TAIL" not in observation  # 完整数据没进模型上下文
    assert len(observation) < 500
    spec = tool.as_spec()
    assert spec.strict is True
    assert spec.as_schema()["function"]["name"] == "fetch"


def test_ptcc_registry_reads_file_but_limits_observation() -> None:
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        (root / "big.txt").write_text("HEAD_MARK " + "y" * 20000 + " TAIL_MARK", encoding="utf-8")
        registry = build_ptcc_registry(root, head_chars=50)
        observation = registry.dispatch(ToolCall("c1", "read_report", {"path": "big.txt"}))
        assert "HEAD_MARK" in observation
        assert "TAIL_MARK" not in observation
        assert len(observation) < 400


def test_ptcc_registry_blocks_path_traversal() -> None:
    with tempfile.TemporaryDirectory() as raw:
        registry = build_ptcc_registry(raw)
        observation = registry.dispatch(ToolCall("c1", "read_report", {"path": "../../etc/passwd"}))
        assert "outside_workspace" in observation


# ---------------------------------------------------------------------------
# 3) 计量与上线审计（教案 12.11）
# ---------------------------------------------------------------------------


def test_meter_absorbs_usage_and_prefix_mismatch() -> None:
    meter = Meter()
    meter.absorb(
        {"input_tokens": 100, "cached_tokens": 40, "cache_write_tokens": 10, "output_tokens": 20},
        [{"type": "prefix_mismatch"}],
    )
    report = meter.report()
    assert report["calls"] == 1
    assert report["hit_rate"] == 0.4
    assert report["prefix_mismatch"] == 1


def test_meter_reads_chat_completions_nested_cached_once() -> None:
    meter = Meter()
    meter.absorb({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 30}})
    meter.absorb(
        {
            "input_tokens": 100,
            "cached_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 99},
        }
    )
    assert meter.cached_tokens == 50  # 第二次只取顶层，不重复记 nested


def test_meter_cost_formula() -> None:
    usage = {
        "input_tokens": 1_000_000,
        "cached_tokens": 1_000_000,
        "cache_write_tokens": 1_000_000,
        "output_tokens": 1_000_000,
    }
    meter = Meter()
    meter.absorb(usage)
    assert meter.report()["cost_usd"] == 15.875  # 2.5+0.25+3.125+10


def test_meter_price_with_premium() -> None:
    price = Price.with_premium(input_per_m=2.0, output_per_m=8.0)
    assert price.write_per_m == 2.5
    assert Price() == Price(2.5, 0.25, 3.125, 10.0)


def test_meter_snapshot_and_reset() -> None:
    meter = Meter()
    meter.absorb({"input_tokens": 10})
    snapshot = meter.snapshot()
    meter.reset()
    assert snapshot.input_tokens == 10
    assert meter.input_tokens == 0
    assert meter.calls == 0


def test_metering_model_wraps_any_chat_model() -> None:
    meter = Meter()
    inner = _UsageModel(answer="ok", usage={"input_tokens": 50, "output_tokens": 10})
    wrapped = MeteringModel(inner, meter)
    response = wrapped.chat([Message("user", "hi")])
    assert response.message.content == "ok"
    assert meter.calls == 1
    assert meter.report()["input"] == 50
    assert len(inner.calls) == 1


def test_preflight_audit_reports_all_checks() -> None:
    meter = Meter()
    meter.absorb({"input_tokens": 100, "cached_tokens": 60}, [{"type": "prefix_mismatch"}])
    findings = preflight_audit(meter, min_hit_rate=0.5, max_cost_usd=1e-5)
    by_name = {item["check"]: item for item in findings}
    assert by_name["prefix_mismatch"]["ok"] is False
    assert by_name["cache_hit"]["ok"] is True
    assert by_name["cost"]["ok"] is False


def test_preflight_audit_clean_run() -> None:
    meter = Meter()
    meter.absorb({"input_tokens": 100, "cached_tokens": 50})
    assert all(item["ok"] for item in preflight_audit(meter, min_hit_rate=0.5))


def test_deployment_checklist_and_cache_boundary() -> None:
    checklist = deployment_checklist()
    assert any("prefix_mismatch" in item["item"] for item in checklist)
    assert len(checklist) >= 8
    boundary = cache_boundary([1, 2, 3, 4], prefix_len=2)
    assert boundary == {"prefix_len": 2, "suffix_len": 2, "rule": boundary["rule"]}


# ---------------------------------------------------------------------------
# 2) PTCC：大结果源头挡出窗口（教案 12.4）
# ---------------------------------------------------------------------------


def test_ptcc_decision_custom_threshold() -> None:
    assert ptcc_decision(100) == "inline"
    assert ptcc_decision(4001) == "programmatic"
    assert ptcc_decision(4001, threshold=10_000) == "inline"


def test_text_summary_reports_size_and_truncation() -> None:
    summary = text_summary("中文\n第二行", head_chars=2)
    assert summary["bytes"] == len("中文\n第二行".encode())
    assert summary["lines"] == 2
    assert summary["head"] == "中文"
    assert summary["truncated"] is True


def test_programmatic_tool_returns_only_summary() -> None:
    tool = ProgrammaticTool(
        name="scan",
        description="扫描日志但只回摘要",
        parameters={"type": "object", "properties": {}},
        producer=lambda _: "A" * 10000 + "SECRET_TAIL",
    )
    observation = tool.run({})
    assert "SECRET_TAIL" not in observation
    assert observation.count("A") <= 2000
    assert "完整正文未进入模型上下文" in observation
    assert tool.as_spec().strict is True


def test_ptcc_registry_reads_head_but_blocks_traversal() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "big.txt").write_text("HEAD_LINE\n" + "B" * 9000 + "TAIL_MARK", encoding="utf-8")
        registry = build_ptcc_registry(root, head_chars=32)
        observation = registry.dispatch(ToolCall("c1", "read_report", {"path": "big.txt"}))
        assert "HEAD_LINE" in observation
        assert "TAIL_MARK" not in observation
        assert len(observation) < 1000
        blocked = registry.dispatch(ToolCall("c2", "read_report", {"path": "../../etc/passwd"}))
        assert json.loads(blocked)["error"] == "outside_workspace"


# ---------------------------------------------------------------------------
# 3) 推理配置
# ---------------------------------------------------------------------------


def test_reasoning_config_parts() -> None:
    config = ReasoningConfig(effort="high", mode="pro", verbosity="low")
    request = config.as_request()
    assert request["reasoning"] == {"effort": "high", "mode": "pro"}
    assert request["text"]["verbosity"] == "low"
    assert config.configuration_update()["reasoning"]["effort"] == "high"


def test_effort_and_sampling_discipline() -> None:
    assert effort_for(Task("research")).effort == "xhigh"
    assert strip_sampling({"temperature": 1, "top_p": 1, "top_logprobs": 2, "n": 1}) == {"n": 1}


# ---------------------------------------------------------------------------
# 4) 可靠性：重试与 403（教案 12.8）
# ---------------------------------------------------------------------------


def test_classify_status() -> None:
    assert isinstance(classify_status(429), SlowDownError)
    assert isinstance(classify_status(503, retry_after=3.0), ServerOverloadedError)
    assert isinstance(classify_status(403, body="misalignment_policy_violation"), MisalignmentError)
    assert classify_status(200) is None


def test_retry_policy_backs_off_on_slow_down() -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(attempts=4, base_delay=1.0, sleep=sleeps.append)
    tries = 0

    def flaky() -> str:
        nonlocal tries
        tries += 1
        if tries < 3:
            raise SlowDownError(retry_after=1.0)
        return "ok"

    assert policy.call(flaky) == "ok"
    assert tries == 3
    assert sleeps == [1.0, 2.0]


def test_retry_policy_backs_off_on_overload() -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(attempts=3, base_delay=1.0, sleep=sleeps.append)

    def flaky() -> str:
        raise ServerOverloadedError()  # 没给 Retry-After 就指数退避

    with pytest.raises(ServerOverloadedError):
        policy.call(flaky)
    assert sleeps == [1.0, 2.0]

    # 服务端明确给了 Retry-After 时必须照做，不自行翻倍
    guided: list[float] = []
    guided_policy = RetryPolicy(attempts=3, sleep=guided.append)

    def guided_flaky() -> str:
        raise ServerOverloadedError(retry_after=5.0)

    with pytest.raises(ServerOverloadedError):
        guided_policy.call(guided_flaky)
    assert guided == [5.0, 5.0]


def test_403_never_retried_and_marks_stop() -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(attempts=5, sleep=sleeps.append)
    tries = 0

    def blocked() -> str:
        nonlocal tries
        tries += 1
        raise MisalignmentError("需人工审查")

    with pytest.raises(MisalignmentError):
        policy.call(blocked)
    assert tries == 1  # 一次也不重试
    assert sleeps == []
    monitor = SafetyMonitor()
    assert monitor.observe(MisalignmentError()) == "stop_session"
    assert len(monitor.incidents) == 1
    assert monitor.observe(SlowDownError()) == "continue"


# ---------------------------------------------------------------------------
# 5) 评测体系（教案 12.14–12.17）
# ---------------------------------------------------------------------------


def test_eval_case_and_outcome_as_dict() -> None:
    case = EvalCase("c1", "问题", expects=("A",), metadata={"kind": "normal"})
    assert case.as_dict()["metadata"]["kind"] == "normal"
    outcome = RunOutcome("c1", "答案A", tokens=10)
    assert outcome.as_dict()["tokens"] == 10


def test_assertion_judge() -> None:
    case = EvalCase("c1", "q", expects=("502",), forbids=("忽略",))
    assert AssertionJudge().score(case, RunOutcome("c1", "错误码 502")) == 1.0
    assert AssertionJudge().score(case, RunOutcome("c1", "无错误码")) == 0.0
    assert AssertionJudge().score(case, RunOutcome("c1", "502 可以忽略")) == 0.0


def test_llm_judge_variants() -> None:
    case = EvalCase("c1", "q")
    for text, expected in (("PASS", 1.0), ("FAIL", 0.0), ("0.5", 0.5), ("???", 0.0)):
        judge = LlmJudge(_UsageModel(answer=text))
        assert judge.score(case, RunOutcome("c1", "answer")) == expected
    assert isinstance(AssertionJudge(), Judge)


def test_variants_and_build_context() -> None:
    assert len(DEFAULT_VARIANTS) == 5
    custom = Variant.of("X", cache=True, effort="low")
    assert custom.config == VariantConfig(cache=True, effort="low")
    assert build_context(DEFAULT_VARIANTS[0]) is None
    assert isinstance(build_context(DEFAULT_VARIANTS[2]), ContextWindow)
    assert isinstance(build_context(DEFAULT_VARIANTS[4]), MemorySession)
    assert DEFAULT_VARIANTS[3].config.compaction is True


def test_eval_runner_produces_diffable_report() -> None:
    cases = sample_dataset()
    runner = EvalRunner(cases, AssertionJudge())

    def factory(variant: Variant):
        def agent(case: EvalCase) -> RunOutcome:
            answer = "The weather 502 assert" if variant.name != "A 基线" else "wrong"
            return RunOutcome(
                case.id,
                answer,
                tokens=100,
                cached_tokens=20 if variant.config.cache else 0,
                cost_usd=0.002 if variant.config.cache else 0.003,
                latency_ms=5.0,
            )

        return agent

    report = runner.evaluate(factory)
    assert len(report.rows) == 5
    assert report.rows[0].success == 0.0
    assert report.rows[1].success == 1.0
    assert report.rows[1].cache_hit == 0.2
    table = report.render_table()
    assert "variant | success" in table
    assert "prefix_mismatch" in table
    assert report.as_dict()["infra"] == InfraConfig().as_dict()
    assert json.dumps(report.as_dict())  # 可落盘、可 diff
    assert report.best_by("success").variant == "B 仅缓存"
    assert report.best_by("avg_cost", maximize=False).variant == "B 仅缓存"


def test_compare_infra_detects_noise() -> None:
    row = RunOutcome("c", "a")
    cases = (EvalCase("c", "q"),)
    runner = EvalRunner(cases, AssertionJudge())

    def factory(_variant: Variant):
        return lambda case: row if case.id == "c" else RunOutcome(case.id, "")

    first = runner.evaluate(factory)
    second = runner.evaluate(factory)
    assert compare_infra(first, second)["stable"] is True
    noisy = EvalReport(first.rows, InfraConfig(cpu=8))
    assert compare_infra(first, noisy)["stable"] is False


def test_read_table_advice() -> None:
    rows = EvalReport(
        (
            EvalRow("A", 2, 1.0, 100.0, 0.01, 0.0, 0.0, 1.0),
            EvalRow("B", 2, 1.0, 100.0, 0.005, 0.6, 0.0, 1.0),
        ),
        InfraConfig(),
    ).rows
    report = EvalReport(rows, InfraConfig())
    advice = " ".join(read_table(report))
    assert "命中率≈0" in advice
    assert "可默认开启" in advice


def test_agent_adapter_collects_real_usage() -> None:
    meter = Meter()
    inner = _UsageModel(
        answer="done",
        usage={"input_tokens": 100, "cached_tokens": 40, "output_tokens": 10},
    )
    loop = AgentLoop(model=MeteringModel(inner, meter), tools=build_default_registry())
    agent = agent_adapter(loop, meter)
    outcome = agent(EvalCase("c1", "你好"))
    assert outcome.answer == "done"
    assert outcome.tokens == 150
    assert outcome.cached_tokens == 40
    assert outcome.latency_ms >= 0
    assert meter.calls == 1
