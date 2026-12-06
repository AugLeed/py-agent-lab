"""第 07 章：上下文三原语的「整合决策层」。

前两章已经把三原语分别落地，本章不重写它们：
    - 第 05 章 context.py：clear_tool_results()（Clearing）+ compact()（Compaction）
    - 第 06 章 memory.py：MemorySession（会话内记忆 + 落盘）

本章补的是教案 7.5 / 7.7 强调的「先测量、再针对性开启、最后组合」：
    - ContextStats       profiling：先找出 token 大头是谁
    - ContextPolicy      配置对象：把三个原语的参数收拢成一份策略（≈ Java record）
    - clear_with_policy  带白名单与最小清理量的 Clearing（教案 7.3）
    - build_compact_instructions  自定义压缩提示词（教案 7.2.3）
    - apply_policy       把 Clearing + Compaction 组合成一个 ContextView

三个不变量贯穿始终：
    1. 所有函数都不修改传入的 history，只返回新的视图（第 02 章底线）
    2. 压缩产物原样透传，不做二次编辑（教案 7.2.7 官方铁律）
    3. 策略是可选的一层，不配置时行为退回第 05/06 章

Java 类比：这一层就是 ContextPolicy record + ContextStats 统计服务 +
一个编排器（Orchestrator），把已有组件按配置串起来。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from agentlab.kernel.context import (
    CLEARED_PLACEHOLDER,
    ContextView,
    Summarizer,
    compact,
    messages_tokens,
)
from agentlab.kernel.protocol import Message

# 可观测字段名，对应 Claude API 响应里的 context_management.applied_edits（教案 7.3.5）。
# 单独定义常量，避免散落的字符串拼写错误。
APPLIED_EDITS = "applied_edits"


@dataclass
class ContextStats:
    """上下文 profiling：统计「钱花在哪了」，决定开哪个原语（教案 7.7）。

    字段：
        tool_result_chars: 观察到的工具输出总字符数
        history_msgs:      当前历史消息条数
        history_chars:     当前历史正文总字符数
        by_tool:           工具名 → 该工具输出字符数（找大头用）

    为什么是可变 dataclass：它是「累积计数器」，需要一路 observe() 累加。
    这与 ContextView / ContextPolicy 相反——那两个是计算完就固定的快照。

    Java 类比：一个带 merge() 的统计 Bean，或 Micrometer 的 Counter 集合。
    """

    tool_result_chars: int = 0
    history_msgs: int = 0
    history_chars: int = 0
    by_tool: dict[str, int] = field(default_factory=dict)

    def observe(self, name: str, output: str) -> None:
        """记录一次工具输出的大小。

        参数：
            name:   工具名；空字符串表示不归属任何工具，只计入总量
            output: 工具返回的观察字符串

        为什么用 dict.get(name, 0)：首次出现时取 0 再加，省掉 if 判断。
        这是 Python 计数的惯用写法，等价于 Java 的 map.merge(name, n, Integer::sum)。
        """
        if not output:
            return
        self.tool_result_chars += len(output)
        if name:
            self.by_tool[name] = self.by_tool.get(name, 0) + len(output)

    def observe_history(self, history: Sequence[Message]) -> None:
        """记录当前历史的规模，作为 profiling 的另一半数据。

        参数：
            history: 消息序列（只读，不改）

        这里用 len(m.content) 而不是 estimate_tokens()：profiling 关心的是
        「相对占比」，字符数足够且口径统一；精确 token 估算留给 ContextView。
        """
        self.history_msgs = len(history)
        self.history_chars = sum(len(m.content) for m in history)

    def report(self, top_n: int = 5) -> dict[str, object]:
        """输出报告：总量 + 占用最大的几个工具。

        参数：
            top_n: 列出前几名，默认 5
        返回：
            可 JSON 序列化的 dict

        sorted(..., key=lambda kv: -kv[1]) 是「按值降序」的简写：
        lambda kv: -kv[1] 把 (名字, 字符数) 里的字符数取负，升序排即降序。
        Java 里是 Comparator.comparingInt<Map.Entry<String, Integer>>::getValue).reversed()。
        """
        top = sorted(self.by_tool.items(), key=lambda kv: -kv[1])[:top_n]
        return {
            "tool_result_chars": self.tool_result_chars,
            "history_msgs": self.history_msgs,
            "history_chars": self.history_chars,
            "top_tools": top,
        }

    def recommend(self) -> str:
        """按教案 7.5.1 决策表给一个「先开哪个」的建议。

        返回：
            "clearing" / "compaction" / "none"

        阈值是教学用的启发式，不是生产调参结论：工具输出占一半以上就先清，
        否则消息条数多就先压。真实项目应当拿这份 report 去人工校准，
        不要三件套全开——这正是教案 7.7 反复强调的「决策纪律」。
        """
        total = self.tool_result_chars + self.history_chars
        if total == 0:
            return "none"
        if self.tool_result_chars / total >= 0.5:
            return "clearing"
        if self.history_msgs >= 20:
            return "compaction"
        return "none"


def build_compact_instructions(*, use_case: str = "research") -> str:
    """生成自定义压缩提示词（教案 7.2.3）。

    参数：
        use_case: "research"（研究型）或 "support"（客服），其它值退回研究型

    为什么必须有这个函数：教案原话——压缩表现「强烈依赖 instructions」，
    不告诉模型保留什么，它就用一个平均模板。把提示词代码化后，
    策略与提示词绑在一起，换场景时不会忘了同步改。

    研究型提示词落实四条：已确认发现（带来源）、已排除假设（写明原因）、
    当前结论与未决问题、用户最新未满足诉求；丢弃搜索日志与重复输出。
    """
    if use_case == "support":
        return "\n".join(
            [
                "请压缩为高保真摘要，必须保留：",
                "- 用户最新且尚未满足的诉求",
                "- 已处理步骤与当前进度",
                "- 未解决事项与约定",
                "应当丢弃：寒暄、重复确认、过程性空话。",
            ]
        )
    return "\n".join(
        [
            "以下是我们在研究任务中不断讨论的内容。请压缩为一份高保真摘要，必须保留：",
            "- 已确认的发现（带来源位置）",
            "- 已被排除的假设（写明为何排除，避免重走弯路）",
            "- 当前结论与未决问题",
            "- 用户最新的、尚未满足的诉求",
            "应当丢弃：过程性的搜索日志、重复的工具输出、调试中间步骤。",
            "输出为结构化的 Markdown，使下一轮对话能无缝继续工作。",
        ]
    )


@dataclass(frozen=True)
class ContextPolicy:
    """三原语的配置集合：什么时候触发、各自怎么调（教案 7.2.2 / 7.3.2 / 7.7）。

    字段：
        clear_trigger:      工具结果清理的 token 阈值；None 表示关闭 Clearing
        clear_keep:         保留最近几条工具结果（官方默认 3）
        clear_at_least:     一次至少清几条；低于此数干脆不清（避免缓存反复失效）
        exclude_tools:      白名单：这些工具的结果永不清理（不可再生 / 唯一依据）
        clear_tool_inputs:  是否连工具输入参数一起清（大 JSON 入参时用）
        compact_trigger:    压缩触发 token 阈值；None  Compaction
        compact_instructions: 自定义压缩提示词——决定压缩质量的关键
        compact_keep_recent: 压缩时末尾保留几条原文

    为什么 frozen=True：策略是「配置数据」，不该在运行时被某个 Loop 顺手改掉。
    exclude_tools 用 tuple 而不是 list：frozen 只冻结字段引用（浅冻结），
    内部若是 list 仍可 append；tuple 才是真的不可变——这正是第 06 章讲过的坑。

    Java 类比：一个 record，research() / support() 是两个静态工厂方法。
    """

    clear_trigger: int | None = 100_000
    clear_keep: int = 3
    clear_at_least: int = 5
    exclude_tools: tuple[str, ...] = ()
    clear_tool_inputs: bool = False
    compact_trigger: int | None = 150_000
    compact_instructions: str = field(default_factory=build_compact_instructions)
    compact_keep_recent: int = 4

    @classmethod
    def research(cls) -> ContextPolicy:
        """研究型预设：大工具结果 + 长分析对话，三件套按需组合。

        锁定 exclude_tools 里的记忆读取工具：它的结果往往是不可再生的
        当前状态快照，清掉会让模型失去唯一依据（教案 7.3.5）。
        """
        return cls(
            clear_trigger=100_000,
            clear_keep=3,
            clear_at_least=5,
            exclude_tools=("memory_view", "memory_list"),
            clear_tool_inputs=True,
            compact_trigger=150_000,
            compact_instructions=build_compact_instructions(use_case="research"),
        )

    @classmethod
    def support(cls) -> ContextPolicy:
        """客服预设：工具结果小、对话长，所以关掉 Clearing 只留 Compaction。

        这就是教案 7.5.2「不要三件套全开」的代码化——先按场景收窄，
        再靠 profiling 校准，而不是每个 Agent 都把三个开关拨到 maximum。
        """
        return cls(
            clear_trigger=None,
            clear_keep=3,
            clear_at_least=5,
            exclude_tools=(),
            clear_tool_inputs=False,
            compact_trigger=120_000,
            compact_instructions=build_compact_instructions(use_case="support"),
        )

    def should_clear(self, tokens: int) -> bool:
        """判断工具结果清理是否该触发。

        参数：
            tokens: 当前估算 token
        返回：
            True 表示达到阈值（或阈值未配置的 False）

        用 is not None 而不是直接 if：0 是个合法的阈值（测试里用来强制触发），
        直接判真值会把 0 当成「未配置」，这是 Python 里很常见的坑。
        """
        return self.clear_trigger is not None and tokens >= self.clear_trigger

    def should_compact(self, tokens: int) -> bool:
        """判断 Compaction 是否该触发，逻辑同 should_clear。"""
        return self.compact_trigger is not None and tokens >= self.compact_trigger

    def as_dict(self) -> dict[str, object]:
        """转成可 JSON 序列化的字典，便于打日志与对照 API 配置。"""
        return {
            "clear_trigger": self.clear_trigger,
            "clear_keep": self.clear_keep,
            "clear_at_least": self.clear_at_least,
            "exclude_tools": list(self.exclude_tools),
            "clear_tool_inputs": self.clear_tool_inputs,
            "compact_trigger": self.compact_trigger,
            "compact_keep_recent": self.compact_keep_recent,
        }


def _call_names(history: Sequence[Message]) -> dict[str, str]:
    """建立 tool_call_id → 工具名的索引。

    参数：
        history: 消息序列
    返回：
        {调用 id: 工具名}，用于判断某条 tool 结果属于哪个工具

    为什么需要它：role="tool" 的消息只有 tool_call_id，没有工具名；
    名字在对应的 assistant 消息的 tool_calls 里。要保护 exclude_tools，
    必须先跨消息把这两者关联起来——这就是「调用历史」（call history）。
    """
    names: dict[str, str] = {}
    for message in history:
        for call in message.tool_calls:
            names[call.id] = call.name
    return names


def clear_with_policy(
    history: Sequence[Message],
    *,
    keep_recent: int = 3,
    exclude_tools: Sequence[str] = (),
    clear_at_least: int = 0,
) -> tuple[list[Message], int, list[dict[str, object]]]:
    """策略化 Clearing：在第 05 章基础上加白名单与「至少清够」约束。

    参数：
        history:        原始历史（不改）
        keep_recent:    保留最近几条工具结果
        exclude_tools:  白名单工具名，其结果永不清理
        clear_at_least: 至少要清几条；候选不足时整次跳过

    返回：
        (新消息列表, 实清条数, applied_edits 观测记录)

    两个新增约束的来由（教案 7.3.5）：
    - exclude_tools：不可重新获取的结果（如记忆快照）清掉就永远丢了
    - clear_at_least：清除会让已缓存的 prompt 前缀失效；反复小幅清理是纯亏，
      所以「要么清够、要么不清」。这正是第 05 章缓存审计在新章节的延续。

    Java 类比：带 Predicate 过滤的 stream().map() + 一条审计日志。
    """
    names = _call_names(history)
    excluded = set(exclude_tools)  # set 做 O(1) 成员判断，与第 05 章 stale 同款

    # 只把「非白名单」的 tool 消息列入可清候选，保持时间顺序。
    candidates = [
        i
        for i, m in enumerate(history)
        if m.role == "tool" and names.get(m.tool_call_id or "", "") not in excluded
    ]
    stale = set(candidates[: max(0, len(candidates) - keep_recent)])

    # 「要么清够、要么不清」：候选不足时直接返回原样副本，避免缓存白失效。
    if len(stale) < clear_at_least:
        edits: list[dict[str, object]] = [
            {
                "type": APPLIED_EDITS,
                "applied": False,
                "reason": "below_clear_at_least",
                "candidates": len(candidates),
                "required": clear_at_least,
            }
        ]
        return list(history), 0, edits

    cleared = 0
    view: list[Message] = []
    for i, message in enumerate(history):
        if i in stale:
            # replace() 生成新 Message（≈ Java wither），原对象不动。
            view.append(replace(message, content=CLEARED_PLACEHOLDER))
            cleared += 1
        else:
            view.append(message)

    edits = [
        {
            "type": APPLIED_EDITS,
            "applied": True,
            "cleared": cleared,
            "kept_recent": keep_recent,
            "excluded_tools": sorted(excluded),
        }
    ]
    return view, cleared, edits


def apply_policy(
    history: Sequence[Message],
    *,
    policy: ContextPolicy,
    summarizer: Summarizer,
    current_tokens: int | None = None,
    protected_prefix: int = 0,
) -> tuple[ContextView, list[dict[str, object]]]:
    """把三原语按策略组合成一次「发给模型的视图」。

    参数：
        history:        真实历史（不动）
        policy:         策略配置
        summarizer:     Compaction 用的摘要函数（可换规则 / 模型摘要器）
        current_tokens: 外部算好的 token；None 时内部估算
        protected_prefix: 开头保护几条（system + few-shot）

    返回：
        (ContextView, applied_edits)

    执行顺序：先 Clearing（便宜、可逆），再 Compaction（贵、有信息损失）。
    这一步的顺序不是随意的——先清掉大体积旧工具结果，摘要器看到的噪声更少，
    压缩质量更高（教案 7.5.3 的协作顺序）。

    铁律：compact() 产出的摘要文本原样保留在视图里，本函数不做任何二次改写。
    压缩产物是「机器状态」而非给人看的摘要（教案 7.2.7）。
    """
    original_tokens = (
        messages_tokens(history) if current_tokens is None else current_tokens
    )
    view: list[Message] = list(history)
    cleared = 0
    compacted = 0
    edits: list[dict[str, object]] = []

    # 两个阈值各自独立判断（基于原始 token），互不遮蔽：
    # 大工具结果多就清，对话本身长就压，两个问题可以同时存在。
    if policy.should_clear(original_tokens):
        view, cleared, edits = clear_with_policy(
            view,
            keep_recent=policy.clear_keep,
            exclude_tools=policy.exclude_tools,
            clear_at_least=policy.clear_at_least,
        )

    if policy.should_compact(original_tokens):
        view, compacted = compact(
            view,
            summarizer=summarizer,
            keep_recent=policy.compact_keep_recent,
            protected_prefix=protected_prefix,
        )

    result = ContextView(
        messages=view,
        cleared=cleared,
        compacted=compacted,
        original_tokens=original_tokens,
        view_tokens=messages_tokens(view),
    )
    return result, edits
