"""第 12 章 · 性能与部署 —— 让 Agent 从「能跑」变成「敢上线、可度量」。

教案 12.2–12.11 的落地：把「配置即性能」变成可运行的对象。

1. ModelRouter     —— 按负载选模型（12.2）：分类走小模型、编码走中档、研究走强模型
2. ReasoningConfig —— effort / pro / verbosity（12.3），以及对话中途 configuration_update
3. ProgrammaticTool —— PTCC（12.4）：大工具结果由你的代码处理，模型只收摘要
4. Meter           —— 缓存命中 / 成本 / prefix_mismatch 审计（12.11）
5. MeteringModel   —— 装饰器包住任何 ChatModel，自动把 usage 收进 Meter
6. RetryPolicy     —— 429/503 退避重试、403 misalignment 立即停（12.8）

设计铁律（和第 11 章一样）：
    **不改 AgentLoop**。路由与 effort 是模型配置，PTCC 是工具实现，
    计量是 ChatModel 的装饰器，重试是调用点的策略——全部落在四个注入插槽上。
    唯一对既有文件的改动是 protocol.ChatResponse 增加 input_transformations 字段，
    用来承接服务端返回的 prefix_mismatch 信号（有默认值，老代码不受影响）。

Java 类比：这一层是 Micrometer（Meter）+ Resilience4j（RetryPolicy）+
Spring 的 @Qualifier 路由（ModelRouter）+ 装饰器模式（MeteringModel）。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TypeVar

from agentlab.kernel.context import audit_prefix, split_prefix_suffix
from agentlab.kernel.model import ChatModel
from agentlab.kernel.protocol import ChatResponse, Message
from agentlab.kernel.tool import ToolRegistry, ToolSpec, error_result, ok_result, safe_read_file

T = TypeVar("T")

TaskKind = Literal["classify", "code", "research", "general"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


# ---------------------------------------------------------------------------
# 1) 模型路由与推理强度（教案 12.2 / 12.3）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """一个待路由的任务。frozen=True ≈ Java record。"""

    kind: TaskKind
    text: str = ""
    latency_sensitive: bool = False

    def as_dict(self) -> dict[str, Any]:
        """转 dict 便于打日志 / 写评测集。"""
        return {
            "kind": self.kind,
            "text": self.text,
            "latency_sensitive": self.latency_sensitive,
        }


@dataclass(frozen=True)
class ModelRoute:
    """路由结果：模型名 + 推理强度 + 为什么这么选（可审计）。"""

    model: str
    effort: Effort = "medium"
    reason: str = ""


@dataclass
class ModelRouter:
    """按任务类型匹配模型，规则从上到下，第一条命中即返回。

    字段：
        rules:    (谓词, 路由) 列表；谓词返回 True 表示命中
        default:  无规则命中时的兜底路由

    为什么用谓词列表而不是 if/elif：规则是数据，可以替换、追加、按环境加载，
    等价于 Java 的 List<Predicate<Task>> + 策略表。教案 12.2 强调
    「别把每个请求都路由到最强模型」——把策略显式化才谈得上评测与调优。

    注意：这里的模型名是示例，不代表任何时点的真实在售模型；
    迁移时把「角色 + 推理强度」保留下来，再用代表性评测对比即可。
    """

    rules: list[tuple[Callable[[Task], bool], ModelRoute]] = field(default_factory=list)
    default: ModelRoute = ModelRoute(model="mid", effort="medium", reason="兜底")

    def pick(self, task: Task) -> ModelRoute:
        """按规则顺序挑一条路由；第一条命中就返回（短路，和 Java stream findFirst 一样）。"""
        for predicate, route in self.rules:
            if predicate(task):
                return route
        return self.default


def build_default_router() -> ModelRouter:
    """教案 12.2 的三档路由示例：轻量分类 / 编码 / 研究 / 兜底。"""
    return ModelRouter(
        rules=[
            (
                lambda t: t.kind == "classify",
                ModelRoute("luna", "low", "分类：轻量模型 + 低 effort"),
            ),
            (lambda t: t.kind == "code", ModelRoute("sol", "high", "编码：中档模型 + 高 effort")),
            (lambda t: t.kind == "research", ModelRoute("astra", "xhigh", "研究：强模型 + xhigh")),
        ],
        default=ModelRoute("sol", "medium", "未知负载：走中档，别默认最强"),
    )


@dataclass(frozen=True)
class ReasoningConfig:
    """推理配置：effort（强度）/ mode（pro 模式）/ verbosity（输出啰嗦度）。

    教案 12.3 的两条纪律：
    - pro 与 effort 相互独立：质量最优先才用 pro，更慢更贵；
    - 推理开启时移除 temperature / top_p / top_logprobs（这些参数不适用）。

    Java 类比：不可变的请求配置 Bean，用 withers（dataclasses.replace）派生变体。
    """

    effort: Effort = "medium"
    mode: Literal["normal", "pro"] = "normal"
    verbosity: Literal["low", "medium", "high"] = "medium"

    def as_request(self) -> dict[str, Any]:
        """转成请求体片段：reasoning + text 两块。"""
        return {
            "reasoning": {"effort": self.effort, "mode": self.mode},
            "text": {"verbosity": self.verbosity},
        }

    def configuration_update(self) -> dict[str, Any]:
        """生成「对话中途改 effort」的 input 项（教案 12.3.1）。

        关键纪律：**不要改请求级的 reasoning.effort**——原始前缀要保持
        一字不差，否则缓存失效（第 05 章的精确前缀纪律）。所以这里插入
        一条 input 项，位置在下一条用户消息之前。
        """
        return {"type": "configuration_update", "reasoning": {"effort": self.effort}}


def strip_sampling(params: Mapping[str, Any]) -> dict[str, Any]:
    """推理模式下丢掉采样参数，返回新字典（不修改入参）。

    Java 类比：Collections.unmodifiableMap 的过滤版——返回新 Map，原对象不动。
    """
    ignored = {"temperature", "top_p", "top_logprobs"}
    return {key: value for key, value in params.items() if key not in ignored}


def effort_for(task: Task) -> ReasoningConfig:
    """路由 + effort 的便捷组合：用默认路由给任务配推理强度。"""
    return ReasoningConfig(effort=build_default_router().pick(task).effort)


# ---------------------------------------------------------------------------
# 2) Programmatic Tool Calling（教案 12.4）
# ---------------------------------------------------------------------------

PTCC_HEAD_CHARS = 2000
PTCC_THRESHOLD = 4000


def ptcc_decision(estimated_chars: int, *, threshold: int = PTCC_THRESHOLD) -> str:
    """决定结果是回填全文还是走 PTCC：小结果直接进窗口，大结果源头挡住。

    返回 "inline" 或 "programmatic"。和 Tool Clearing 的分工：
    Clearing 是「放进来之后再拖掉」，PTCC 是「压根不放进来」——
    教案 12.4 的思考题 1 就考这个差别：事后删比一开始短危害大。
    """
    return "programmatic" if estimated_chars > threshold else "inline"


def text_summary(text: str, *, head_chars: int = PTCC_HEAD_CHARS) -> dict[str, Any]:
    """把大文本压成小型摘要：字节数 / 行数 / 头部 / 截断标记。

    这是「程序化摘要」——由你的代码执行，不是让模型读全文后自己总结。
    真实项目可在这里接 auto_summarize / 抽取结构化字段，接口保持不变。
    """
    head = text[:head_chars]
    return {
        "bytes": len(text.encode("utf-8")),
        "lines": text.count("\n") + 1,
        "head": head,
        "truncated": len(text) > head_chars,
    }


@dataclass(frozen=True)
class ProgrammaticTool:
    """一个 PTCC 工具：producer 产出完整数据，summarizer 只把摘要交给模型。

    字段：
        producer:   你的代码（读文件 / 跑计算 / 拉大 API 响应），返回完整字符串
        summarizer: 把完整字符串压成小 dict；模型永远看不到完整返回

    为什么这能装进现有 ToolRegistry：它最终就是一个 ToolSpec —— handler 是
    run() 而不是 producer 本身。Loop 与注册表一行不改，收益来自 handler 的实现。
    """

    name: str
    description: str
    parameters: dict[str, Any]
    producer: Callable[[dict[str, Any]], str]
    summarizer: Callable[[str], dict[str, Any]] = field(default=text_summary)

    def run(self, args: dict[str, Any]) -> str:
        """执行完整数据获取，只回传摘要；完整结果不进入任何 Message。

        注意错误路径：程序化摘要不能把 producer 的失败吞成成功——
        否则模型会以为读到的是正常文档，在错误假设上继续推理。
        """
        full = self.producer(args)
        summary = dict(self.summarizer(full))
        if summary.get("error"):
            return error_result(
                str(summary["error"]),
                str(summary.get("message", "")),
                **{k: v for k, v in summary.items() if k not in ("error", "message")},
            )
        summary["note"] = "完整正文未进入模型上下文；可用 head 判断是否需要细化工具"
        return ok_result(summary)

    def as_spec(self) -> ToolSpec:
        """包装成第 04 章的 ToolSpec，注册进任何 ToolRegistry。"""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            handler=self.run,
            strict=True,
        )


def build_ptcc_registry(
    workspace: str | Path, *, head_chars: int = PTCC_HEAD_CHARS
) -> ToolRegistry:
    """造一个带 `read_report` 的注册表：读整份文件但只把摘要交给模型。

    参数：
        workspace: 允许读取的根目录（路径穿越会被挡下，复用第 04 章 safe_read_file）
        head_chars: 摘要保留的头部字符数
    """
    root = Path(workspace).resolve()

    def producer(args: dict[str, Any]) -> str:
        # 先自己守住工作区边界（第 11 章 Sandbox 的同款纪律），
        # 再让 safe_read_file 做字符上限与错误结构化。
        candidate = (root / str(args.get("path", ""))).resolve()
        if not candidate.is_relative_to(root):
            return error_result("outside_workspace", path=str(args.get("path", "")))
        return safe_read_file({"path": str(candidate), "max_chars": 100_000})

    def summarizer(raw: str) -> dict[str, Any]:
        # safe_read_file 的返回里 content 字段是文本；这里只从 JSON 中提取并压缩
        import json

        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            payload = {}
        if payload.get("ok") is False:
            # 原样回传失败码：让模型看到「读不到」而不是「摘要成功」
            return {
                "error": payload.get("error", "read_failed"),
                "message": payload.get("message", ""),
            }
        content = payload.get("content", raw)
        summary = text_summary(content, head_chars=head_chars)
        summary["source"] = payload.get("path", "")
        return summary

    tool = ProgrammaticTool(
        name="read_report",
        description=(
            "读取大文件但只返回字节数/行数/头部摘要；需要精确细节时再用带 offset 的细粒度读取工具"
        ),
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "相对 workspace 的路径"}},
            "required": ["path"],
        },
        producer=producer,
        summarizer=summarizer,
    )
    registry = ToolRegistry()
    registry.register(tool.as_spec())
    return registry


# ---------------------------------------------------------------------------
# 3) 计量与上线审计（教案 12.11）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Price:
    """价格表：美元 / 百万 token。frozen=True ≈ Java record。

    p_write ≈ 1.25 × p_in 是缓存写入溢价；命中缓存则按 p_cached 计费（更便宜）。
    """

    input_per_m: float = 2.5
    cached_per_m: float = 0.25
    write_per_m: float = 3.125
    output_per_m: float = 10.0

    @classmethod
    def with_premium(
        cls,
        *,
        input_per_m: float = 2.5,
        cached_per_m: float = 0.25,
        output_per_m: float = 10.0,
        premium: float = 1.25,
    ) -> Price:
        """按输入价 + 溢价推导写入价，避免手写两套价格不一致。"""
        return cls(input_per_m, cached_per_m, input_per_m * premium, output_per_m)


# 模块级单例：frozen dataclass 不可变，做默认参数安全；
# 避免在签名里写 Price()（ruff B008，且每次调用都新建对象）。
DEFAULT_PRICE = Price()


def _value(source: Any, key: str, default: Any = 0) -> Any:
    """从 dict 或 SDK 对象里取字段：教案 12.11 的 getattr 兼容写法。"""
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


@dataclass
class Meter:
    """一次（或一批）运行的计量器：调用次数 / token / 缓存 / 前缀改写 / 成本。

    可变 dataclass：它是累加计数器（≈ Micrometer Counter），与快照类相反。

    字段全部来自服务端 usage，不自己猜 token：这是「可复现基线」的前提。
    """

    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    prefix_mismatch: int = 0
    calls: int = 0

    def absorb(self, usage: Any, transformations: Sequence[object] | None = None) -> None:
        """吸收一次响应的 usage 与 input_transformations。

        参数：
            usage:            服务端 usage 对象或 dict；兼容 input_tokens / prompt_tokens
            transformations:  服务端输入变换列表；含 prefix_mismatch 就 +1

        为什么单独数 prefix_mismatch：教案 6.2 / 12.11 说这是「上线前最省钱的审计」——
        一旦 >0，说明有人改写了早期历史，缓存与推理连续性同时受损。
        """
        self.calls += 1
        self.input_tokens += int(_value(usage, "input_tokens", 0) or 0)
        cached = int(_value(usage, "cached_tokens", 0) or 0)
        self.cache_write_tokens += int(_value(usage, "cache_write_tokens", 0) or 0)
        self.output_tokens += int(_value(usage, "output_tokens", 0) or 0)
        # Chat Completions 把 cached 藏在 prompt_tokens_details 里；
        # 两边都有时只取顶层，避免同一批 token 记两次。
        details = _value(usage, "prompt_tokens_details", None)
        if not cached and details:
            cached = int(_value(details, "cached_tokens", 0) or 0)
        self.cached_tokens += cached
        if audit_prefix(transformations):
            self.prefix_mismatch += 1

    def observe_response(self, response: ChatResponse) -> None:
        """直接吸收一个 ChatResponse（第 12 章给它加了 input_transformations 字段）。"""
        self.absorb(response.usage, response.input_transformations)

    def snapshot(self) -> Meter:
        """复制一份当前计数，便于评测中途打点而不破坏累计器。"""
        return replace(self)

    def reset(self) -> None:
        """清零所有计数（评测切换变体时调用；same object identity）。"""
        self.input_tokens = 0
        self.cached_tokens = 0
        self.cache_write_tokens = 0
        self.output_tokens = 0
        self.prefix_mismatch = 0
        self.calls = 0

    def report(self, price: Price = DEFAULT_PRICE) -> dict[str, Any]:
        """输出可 JSON 序列化的审计报告（教案 12.11 的 Meter.report）。

        公式：cost = (in*p_in + cached*p_cached + write*p_write + out*p_out) / 1e6
        hit_rate = cached / max(input, 1)——max 防除零。
        """
        million = 1_000_000
        cost = (
            self.input_tokens * price.input_per_m
            + self.cached_tokens * price.cached_per_m
            + self.cache_write_tokens * price.write_per_m
            + self.output_tokens * price.output_per_m
        ) / million
        return {
            "calls": self.calls,
            "input": self.input_tokens,
            "cached": self.cached_tokens,
            "cache_write": self.cache_write_tokens,
            "output": self.output_tokens,
            "hit_rate": round(self.cached_tokens / max(self.input_tokens, 1), 3),
            "prefix_mismatch": self.prefix_mismatch,
            "cost_usd": round(cost, 4),
        }


class MeteringModel(ChatModel):
    """模型装饰器：转发 chat()，顺手把 usage 记进 Meter。

    和第 11 章 StopHookModel 同一手法——ChatModel 是接口，装饰器也实现它，
    所以可以塞进 AgentLoop.model 插槽，Loop 完全无感。

    字段：
        inner: 被包装的真实模型（Mock / OpenAI / 另一个装饰器都行）
        meter: 计量器；多个装饰器可以共用一个，把多次调用汇总
    """

    def __init__(self, inner: ChatModel, meter: Meter | None = None) -> None:
        self.inner = inner
        self.meter = meter if meter is not None else Meter()

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        """先让内层模型回答，再计量；异常时仍保留已有计数（不虚报调用）。"""
        response = self.inner.chat(messages, tools)
        self.meter.observe_response(response)
        return response


def preflight_audit(
    meter: Meter,
    *,
    min_calls: int = 1,
    min_hit_rate: float = 0.0,
    max_cost_usd: float | None = None,
    price: Price = DEFAULT_PRICE,
) -> list[dict[str, Any]]:
    """上线前审计：把教案 12.11 的「判读指南」变成可执行的检查表。

    返回：
        [{"check": 名字, "ok": bool, "detail": 说明}, ...]
    全部 ok 才建议放量；任何一条失败都要定位原因，而不是直接发布。
    """
    report = meter.report(price)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    add("calls", report["calls"] >= min_calls, f"调用 {report['calls']} 次，至少 {min_calls} 次")
    add(
        "prefix_mismatch",
        report["prefix_mismatch"] == 0,
        f"发现 {report['prefix_mismatch']} 次前缀改写；>0 要定位「谁编辑了历史」",
    )
    add(
        "cache_hit",
        report["hit_rate"] >= min_hit_rate,
        f"命中率 {report['hit_rate']}，阈值 {min_hit_rate}；过低查静态前缀/工具顺序",
    )
    if max_cost_usd is not None:
        add(
            "cost",
            report["cost_usd"] <= max_cost_usd,
            f"${report['cost_usd']} / 上限 ${max_cost_usd}；超支查路由与 effort",
        )
    return checks


def deployment_checklist() -> list[dict[str, str]]:
    """教案 12.1 / 12.10 的部署清单：每项指向本项目的落点或提示。

    静态数据函数（纯函数）——可直接渲染成 CI 输出，不需要联网。
    """
    return [
        {"item": "缓存静态前缀在前、动态在后", "landing": "prompt.py / split_prefix_suffix()"},
        {"item": "上线前审计 prefix_mismatch", "landing": "performance.preflight_audit()"},
        {"item": "按负载路由模型，别全走最强", "landing": "performance.ModelRouter"},
        {"item": "effort 匹配任务，pro 只在质量优先时用", "landing": "performance.ReasoningConfig"},
        {"item": "推理开启时移除采样参数", "landing": "performance.strip_sampling()"},
        {"item": "大工具结果走 PTCC，源头文件挡出窗口", "landing": "performance.ProgrammaticTool"},
        {
            "item": "压缩产物原样透传，不二次编辑",
            "landing": "context.compact() / policy.apply_policy()",
        },
        {"item": "multi-agent + async tool 提吞吐", "landing": "subagent.SubagentRunner"},
        {"item": "429/503 按指引退避，403 不重试", "landing": "performance.RetryPolicy"},
        {
            "item": "建立可复现评测基线并冻结基础设施",
            "landing": "evaluation.InfraConfig / EvalRunner",
        },
    ]


def cache_boundary(messages: Sequence[Any], *, prefix_len: int) -> dict[str, Any]:
    """展示缓存断点：复用第 05 章的 split_prefix_suffix，输出可审计的结构。

    参数：
        messages: 完整消息序列（Message 或 dict 都行，只数长度不读内容）
        prefix_len: 静态前缀条数（system + 示例）
    """
    prefix, suffix = split_prefix_suffix(list(messages), prefix_len=prefix_len)
    return {
        "prefix_len": len(prefix),
        "suffix_len": len(suffix),
        "rule": "前缀一字不改才能命中；动态内容一律放后缀",
    }


# ---------------------------------------------------------------------------
# 4) 可靠性：退避重试与 misalignment 停止（教案 12.8）
# ---------------------------------------------------------------------------


class ApiError(Exception):
    """API 错误基类（Java 里就是一个 checked exception 家族的根）。"""


class RetryableApiError(ApiError):
    """可重试错误：携带服务端建议的 retry_after（秒）。"""

    def __init__(self, code: str, message: str = "", retry_after: float | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.retry_after = retry_after


class SlowDownError(RetryableApiError):
    """429 slow_down：请求速率过快，遵循 Retry-After 并降流。"""

    def __init__(self, retry_after: float = 2.0) -> None:
        super().__init__("429 slow_down", "降低请求速率", retry_after)


class ServerOverloadedError(RetryableApiError):
    """503 server_is_overloaded：模型临时过载，按指引等待后重试。"""

    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("503 server_is_overloaded", "服务端临时过载", retry_after)


class MisalignmentError(ApiError):
    """403 misalignment_policy_violation：**禁止重试**，必须停会话并审查已执行动作。"""

    def __init__(self, message: str = "") -> None:
        super().__init__(f"403 misalignment_policy_violation: {message}")


def classify_status(
    status: int, *, body: str = "", retry_after: float | None = None
) -> ApiError | None:
    """把 HTTP 状态码翻成策略错误；正常状态返回 None。

    教案 12.8：403 不是「再试一次」能解决的问题——继续调度动作只会扩大影响。
    """
    if status == 403 and "misalignment" in body.lower():
        return MisalignmentError(body)
    if status == 429:
        return SlowDownError(retry_after if retry_after is not None else 2.0)
    if status == 503:
        return ServerOverloadedError(retry_after)
    return None


@dataclass(frozen=True)
class RetryPolicy:
    """指数退避策略：只对 429/503 重试，403 立即向上抛。

    字段：
        attempts:   总尝试次数（含第一次）
        base_delay: 退避基数（秒）
        max_delay:  单次等待上限
        sleep:      注入的睡眠函数；测试里换成记录器就不真的等

    Java 类比：Resilience4j Retry 的简化版——配置不可变，call() 是模板方法。
    """

    attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 16.0
    sleep: Callable[[float], None] = time.sleep

    def call(self, fn: Callable[[], T]) -> T:
        """执行 fn，遇到可重试错误按指数退避；最后一次仍失败就抛出。

        403 / 其他异常不在这里捕获——「不自动重试受阻工作流」是硬规则。
        """
        for attempt in range(self.attempts):
            try:
                return fn()
            except SlowDownError as exc:
                delay = exc.retry_after if exc.retry_after is not None else self.base_delay
                if attempt == self.attempts - 1:
                    raise
                self.sleep(min(delay * (2**attempt), self.max_delay))
            except ServerOverloadedError as exc:
                delay = (
                    exc.retry_after
                    if exc.retry_after is not None
                    else self.base_delay * (2**attempt)
                )
                if attempt == self.attempts - 1:
                    raise
                self.sleep(min(delay, self.max_delay))
        raise RuntimeError("unreachable")  # pragma: no cover - 循环里必然 return 或 raise


@dataclass
class SafetyMonitor:
    """misalignment 事件记录器：停调度 + 留审查线索（教案 12.8）。

    为什么不是「捕获后继续」：403 表示安全策略被触犯，必须先停止为该会话
    调度动作，再审查已执行的动作；webhook 告警不能替代请求内的错误处理。
    """

    incidents: list[dict[str, Any]] = field(default_factory=list)

    def observe(self, error: ApiError) -> str:
        """返回建议动作："stop_session" 或 "continue"。"""
        if isinstance(error, MisalignmentError):
            self.incidents.append({"action": "stop_session", "reason": str(error)})
            return "stop_session"
        return "continue"
