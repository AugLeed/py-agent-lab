"""第 12 章 · 评测 —— 先会测，再谈调（教案 12.14–12.17）。

教案把「评测体系」拆成四件事，这里逐件落地：

1. EvalCase / Judge  —— 评测集 + 判定器：断言式 / LLM 裁判（12.17.1）
2. Variant           —— 五组对照实验：基线 / 缓存 / Clearing / Compaction / 全开（12.14.1）
3. EvalRunner        —— 同一评测集跑多组配置，产出可 diff 的表格（12.17）
4. InfraConfig       —— 冻结 CPU/内存/超时/并发，识别「更大的 VM」噪音（12.14.2）

设计原则：
    **评测不是模型的事，是框架的事**。判定器、变体、基础设施配置全是显式数据，
    跑出来的报告能进版本库做 diff——这就是「可复现基线」的含义。

    Agent 本身通过 Callable[[EvalCase], RunOutcome] 注入，因此 Mock、真实 Loop、
    子代理都能用同一套 runner 评测；不绑定任何厂商 SDK。

Java 类比：JUnit 的 ParameterizedTest（变体） + TestSpec（用例） +
AssertJ（判定器） + JMH 的报告表（对照与冻结环境）。
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from agentlab.kernel.context import ContextProvider, ContextWindow
from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.memory import MemorySession
from agentlab.kernel.model import ChatModel
from agentlab.kernel.performance import DEFAULT_PRICE, Meter, Price
from agentlab.kernel.protocol import ChatResponse, Message

# 评测函数类型：给一个用例，跑出一次结果。
AgentFn = Callable[["EvalCase"], "RunOutcome"]
AgentFactory = Callable[["Variant"], AgentFn]


# ---------------------------------------------------------------------------
# 1) 数据模型：基础设施 / 用例 / 结果
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InfraConfig:
    """冻结的基础设施配置（教案 12.14.2）。

    为什么必须写进报告：Agentic 评测里「环境是解题过程的一部分」。
    Anthropic 实测同一模型在不同资源配置下 Terminal-Bench 2.0 差 6 个百分点——
    排行榜头名之间的差距可能还没噪音大。跨模型对比前先跑空载对照。

    frozen=True ≈ Java record；字段全部是值类型，可哈希、可比较、可落盘。
    """

    cpu: int = 1
    memory_mb: int = 2048
    timeout_s: int = 60
    concurrency: int = 1
    region: str = "local"
    image: str = "python3.12"

    def as_dict(self) -> dict[str, Any]:
        """转 dict 写进报告，保证「同一张卷子」可追溯。"""
        return {
            "cpu": self.cpu,
            "memory_mb": self.memory_mb,
            "timeout_s": self.timeout_s,
            "concurrency": self.concurrency,
            "region": self.region,
            "image": self.image,
        }


@dataclass(frozen=True)
class EvalCase:
    """一个评测用例：输入 + 断言条件。

    字段：
        expects: 回答里必须出现的片段（断言式判定）
        forbids: 回答里绝不能出现的片段
        metadata: 场景标签，便于按子集分析（frozen 是浅冻结，dict 内容仍可变）

    好用例覆盖三类：正常、边界、失败恢复（教案 12.14 第 1 条）。
    """

    id: str
    prompt: str
    expects: tuple[str, ...] = ()
    forbids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """转 dict 便于把评测集落盘（与报告一起进版本库做 diff）。"""
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expects": list(self.expects),
            "forbids": list(self.forbids),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class RunOutcome:
    """一次运行的观测结果：回答 + 成本/延迟/缓存指标。

    这里的 token / cost 由 Meter 从服务端 usage 收取，不用自己估算——
    估算值不能做基线（教案 12.14 的「可观测性：日志可 diff」）。
    """

    case_id: str
    answer: str
    tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    prefix_mismatch: int = 0
    tool_calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        """转 dict 便于落盘/打日志。"""
        return {
            "case_id": self.case_id,
            "answer": self.answer,
            "tokens": self.tokens,
            "cached_tokens": self.cached_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "prefix_mismatch": self.prefix_mismatch,
            "tool_calls": self.tool_calls,
        }


# ---------------------------------------------------------------------------
# 2) 判定器：断言式与 LLM 裁判（教案 12.17.1）
# ---------------------------------------------------------------------------


@runtime_checkable
class Judge(Protocol):
    """判定器协议：给用例与结果打分（0.0–1.0）。

    Python 的 Protocol ≈ Java interface，但不要求显式 implements（鸭子类型）。
    任何有 score(case, outcome) 方法的对象都能插进 EvalRunner。
    """

    def score(self, case: EvalCase, outcome: RunOutcome) -> float: ...


@dataclass(frozen=True)
class AssertionJudge:
    """断言式判定：expects 全出现、forbids 全不出现才得 1 分。

    适用场景：任务自带期望（「必须包含错误码 502」「必须是 JSON」）。
    这是最可靠、最便宜的判定方式——能断言就别上模型裁判。
    """

    def score(self, case: EvalCase, outcome: RunOutcome) -> float:
        """返回 1.0 或 0.0；大小写敏感，避免误判掩盖真实退化。"""
        answer = outcome.answer
        if not all(token in answer for token in case.expects):
            return 0.0
        if any(token in answer for token in case.forbids):
            return 0.0
        return 1.0


@dataclass(frozen=True)
class LlmJudge:
    """LLM-as-judge：用另一个模型按 rubric 打分（教案 12.17.1 第 2 种）。

    字段：
        model: 裁判模型；建议与主 agent 不同，降低「同源偏见」
        rubric: 评分标准，写在 prompt 里

    注意：**裁判本身也要评测**——先用一小批人工标注的样本验证裁判一致性，
    否则你只是在测量裁判的偏好。高风险任务保留人工抽检。
    """

    model: ChatModel
    rubric: str = "回答是否准确、完整、简洁？只输出 PASS 或 FAIL。"

    def score(self, case: EvalCase, outcome: RunOutcome) -> float:
        """调用裁判模型，解析 PASS/FAIL 或 0–1 的小数。解析失败记 0 分。"""
        prompt = (
            f"评分标准：{self.rubric}\n"
            f"任务：{case.prompt}\n"
            f"待评回答：{outcome.answer}\n"
            "只输出 PASS、FAIL 或 0–1 的数字："
        )
        response: ChatResponse = self.model.chat([Message("user", prompt)])
        text = response.message.content.strip().upper()
        if text.startswith("PASS"):
            return 1.0
        if text.startswith("FAIL"):
            return 0.0
        try:
            return max(0.0, min(1.0, float(text)))
        except ValueError:
            return 0.0


# ---------------------------------------------------------------------------
# 3) 对照实验变体（教案 12.14.1）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariantConfig:
    """一个变体的开关集合：缓存 / Clearing / Compaction / Memory / effort。

    为什么用布尔开关而不是直接塞对象：变体要能写进 JSON、进版本库做 diff。
    具体对象由 build_context() 按开关组装——数据与分析分离。
    """

    cache: bool = False
    clearing: bool = False
    compaction: bool = False
    memory: bool = False
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    def as_dict(self) -> dict[str, Any]:
        """转 dict，作为报告的一部分落盘。"""
        return {
            "cache": self.cache,
            "clearing": self.clearing,
            "compaction": self.compaction,
            "memory": self.memory,
            "effort": self.effort,
        }


@dataclass(frozen=True)
class Variant:
    """实验组：名字 + 配置。名字用于报告表格的行标签。"""

    name: str
    config: VariantConfig

    @classmethod
    def of(cls, name: str, **kwargs: Any) -> Variant:
        """便捷构造器：Variant.of("B 仅缓存", cache=True)。"""
        return cls(name, VariantConfig(**kwargs))


DEFAULT_VARIANTS: tuple[Variant, ...] = (
    Variant.of("A 基线"),
    Variant.of("B 仅缓存", cache=True),
    Variant.of("C +Clearing", cache=True, clearing=True),
    Variant.of("D +Compaction", cache=True, clearing=True, compaction=True),
    Variant.of("E 全开", cache=True, clearing=True, compaction=True, memory=True),
)


def build_context(variant: Variant) -> ContextProvider | None:
    """把变体开关翻译成已有的 ContextProvider（复用第 05/06 章，不重写）。

    优先级：memory 开着就用 MemorySession（它有 prepare() 满足协议），
    否则 clearing/compaction 开着用 ContextWindow，全关时返回 None（裸 history）。
    """
    if variant.config.memory:
        return MemorySession(max_recent=8, keep_recent=2)
    if variant.config.clearing or variant.config.compaction:
        return ContextWindow(
            keep_recent=2,
            # 压缩只在明确开启时发生：教案强调「压缩不是撞上限才做，而是里程碑后做」
            compact_after=12 if variant.config.compaction else None,
        )
    return None


# ---------------------------------------------------------------------------
# 4) 报告与 runner（教案 12.14 / 12.17）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalRow:
    """一个变体的汇总行。frozen=True ≈ 统计快照 record。"""

    variant: str
    cases: int
    success: float
    avg_tokens: float
    avg_cost: float
    cache_hit: float
    prefix_mismatch_ratio: float
    avg_latency_ms: float

    def as_dict(self) -> dict[str, Any]:
        """转 dict 供表格渲染与落盘。"""
        return {
            "variant": self.variant,
            "cases": self.cases,
            "success": self.success,
            "avg_tokens": self.avg_tokens,
            "avg_cost": self.avg_cost,
            "cache_hit": self.cache_hit,
            "prefix_mismatch_ratio": self.prefix_mismatch_ratio,
            "avg_latency_ms": self.avg_latency_ms,
        }


@dataclass(frozen=True)
class EvalReport:
    """评测报告：所有变体的行 + 冻结的基础设施配置。"""

    rows: tuple[EvalRow, ...]
    infra: InfraConfig
    variants: tuple[Variant, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """整体转 dict：写进 doc/ch12/eval_report.json，跑两次可 diff。"""
        return {
            "infra": self.infra.as_dict(),
            "variants": [v.config.as_dict() for v in self.variants],
            "rows": [row.as_dict() for row in self.rows],
        }

    def render_table(self) -> str:
        """渲染成纯文本表格：列名固定，方便 git diff 逐列比较。"""
        cols = [
            "variant",
            "success",
            "avg_tokens",
            "avg_cost",
            "cache_hit",
            "prefix_mismatch",
            "avg_ms",
        ]
        keys = [
            "variant",
            "success",
            "avg_tokens",
            "avg_cost",
            "cache_hit",
            "prefix_mismatch_ratio",
            "avg_latency_ms",
        ]
        lines = [" | ".join(cols)]
        for row in self.rows:
            data = row.as_dict()
            lines.append(" | ".join(str(data[key]) for key in keys))
        return "\n".join(lines)

    def best_by(self, metric: str, *, maximize: bool = True) -> EvalRow:
        """按某指标挑最优组；maximize=False 表示越小越好（如成本）。"""
        values = [row.as_dict()[metric] for row in self.rows]
        best = max(values) if maximize else min(values)
        return self.rows[values.index(best)]


@dataclass
class EvalRunner:
    """评测执行器：同一套用例跑多个变体，产出可复现报告。

    字段：
        cases:    评测集
        judge:    判定器（断言 / LLM 裁判）
        variants: 对照实验组；默认教案 12.14.1 的五组
        infra:    冻结的基础设施配置——报告里必带

    为什么 agent 用工厂而不是单个 agent：每个变体的配置不同，
    agent_factory(variant) 按配置构造被测对象，这是 JUnit ParameterizedTest 的思路。
    """

    cases: Sequence[EvalCase]
    judge: Judge
    variants: Sequence[Variant] = DEFAULT_VARIANTS
    infra: InfraConfig = field(default_factory=InfraConfig)

    def evaluate(self, agent_factory: AgentFactory) -> EvalReport:
        """串行跑完每组 × 每例，汇总成 EvalReport。

        串行是刻意选择：并行会引入调度噪音，违反「冻结基础设施」的纪律。
        每组结束后无需清理状态——agent_factory 应为每组返回独立实例。
        """
        rows: list[EvalRow] = []
        for variant in self.variants:
            agent = agent_factory(variant)
            outcomes = [agent(case) for case in self.cases]
            n = max(len(outcomes), 1)
            scores = [
                self.judge.score(case, outcome)
                for case, outcome in zip(self.cases, outcomes, strict=True)
            ]
            rows.append(
                EvalRow(
                    variant=variant.name,
                    cases=len(outcomes),
                    success=round(sum(scores) / n, 3),
                    avg_tokens=round(statistics.mean(o.tokens for o in outcomes), 1),
                    avg_cost=round(statistics.mean(o.cost_usd for o in outcomes), 4),
                    cache_hit=round(
                        statistics.mean(o.cached_tokens / max(o.tokens, 1) for o in outcomes),
                        3,
                    ),
                    prefix_mismatch_ratio=round(sum(o.prefix_mismatch for o in outcomes) / n, 3),
                    avg_latency_ms=round(statistics.mean(o.latency_ms for o in outcomes), 1),
                )
            )
        return EvalReport(tuple(rows), self.infra, tuple(self.variants))


def agent_adapter(
    loop: AgentLoop,
    meter: Meter,
    *,
    price: Price = DEFAULT_PRICE,
) -> AgentFn:
    """把一个 AgentLoop 包装成评测函数（注入 Meter 收集真实 usage）。

    要求 loop.model 是 MeteringModel（或等价物）——否则 meter 收不到数据，
    报告里的 token / cost 会全是 0，这正是「先确认观测链路」的教学点。
    """

    def run(case: EvalCase) -> RunOutcome:
        meter.reset()
        start = time.perf_counter()
        answer = loop.run(case.prompt)
        latency_ms = (time.perf_counter() - start) * 1000
        report = meter.report(price)
        return RunOutcome(
            case_id=case.id,
            answer=answer,
            tokens=report["input"] + report["cached"] + report["output"],
            cached_tokens=report["cached"],
            cost_usd=float(report["cost_usd"]),
            latency_ms=latency_ms,
            prefix_mismatch=int(report["prefix_mismatch"]),
        )

    return run


def compare_infra(
    first: EvalReport, second: EvalReport, *, metric: str = "success", tolerance: float = 0.03
) -> dict[str, Any]:
    """空载对照：同一配置跑两次，差异超阈值说明环境不稳（12.14.2）。

    例：换模型前先确认「不动模型、只重跑」的 success 差 < 3 个百分点；
    否则你看到的提升可能只是更大的 VM / 更闲的机器。
    """
    if first.infra != second.infra:
        return {"stable": False, "reason": "两次运行的基础设施配置不同"}
    deltas = []
    for left, right in zip(first.rows, second.rows, strict=True):
        deltas.append(abs(float(left.as_dict()[metric]) - float(right.as_dict()[metric])))
    stable = bool(deltas) and max(deltas) <= tolerance
    return {
        "stable": stable,
        "max_delta": round(max(deltas), 3) if deltas else 0.0,
        "tolerance": tolerance,
    }


def read_table(report: EvalReport) -> list[str]:
    """按教案 12.17.2 的读表决策规则，把报告翻译成人话建议。"""
    advice: list[str] = []
    by_name = {row.variant: row for row in report.rows}
    base = report.rows[0] if report.rows else None
    for row in report.rows:
        if row.cache_hit == 0:
            advice.append(f"{row.variant}: 命中率≈0 → 回查前缀是否被改写、工具顺序是否稳定")
        if base is not None and row is not base:
            if row.success == base.success and row.avg_cost < base.avg_cost:
                advice.append(f"{row.variant}: 成功率不变且更便宜 → 可默认开启")
            if row.success > base.success and row.avg_cost > base.avg_cost:
                advice.append(f"{row.variant}: 质量更高但更贵 → 按业务价值取舍")
    if "cache" in by_name:
        advice.append("检查降 effort 组：若成功率明显掉，说明该任务需要更高推理强度")
    return advice


def sample_dataset() -> tuple[EvalCase, ...]:
    """教案 12.17 的示例评测集：翻译 / 日志诊断 / 写单测。

    生产环境要换成代表性多轮任务，覆盖正常、边界与失败恢复。
    """
    return (
        EvalCase("translate", "把这句话翻译成英文：今天天气很好。", expects=("The weather",)),
        EvalCase("log", "从日志找出错误码：ERROR 502 upstream timeout", expects=("502",)),
        EvalCase("unit", "给函数写单测：def add(a,b): return a+b", expects=("assert",)),
    )
