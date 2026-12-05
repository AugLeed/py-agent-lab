"""第 05 章 · 上下文设计 —— 让 Loop 跑得快、省。

教案 05 的核心结论：**Context 是有限资源**。窗口里每一个 token 都会消耗
注意力预算（Attention Budget），且信息越多召回越差（Context Rot）——是
梯度式退化，不是硬悬崖。所以目标不是"塞得最多"，而是"单位 token 的信号密度最高"。

本章把教案里能落成代码的三件事做出来：

1. **看清窗口里有什么**（教案 5.2）：`analyze_context()` 按 System / Tools /
   Examples / History / External 五类统计 token 占比。先看清楚，才谈优化。
2. **四把手术刀**（教案 5.3）：本模块实现前两把 ——
   `clear_tool_results()`（Tool Clearing：丢弃旧的可重取工具结果，保留调用记录）
   和 `compact()`（Compaction：把历史蒸馏成高保真摘要）。第三把 Memory 留第 06 章，
   第四把 Subagents 留第 10 章。`ContextWindow.prepare()` 把两把刀组合成"视图"。
3. **保住精确前缀**（教案 5.5 / 5.6）：`split_prefix_suffix()` 切出稳定前缀 /
   可变后缀，`audit_prefix()` 检测 prefix_mismatch（改写早期历史会丢推理、毁缓存）。

最关键的设计决策 —— **裁剪只发生在"视图"，不改动真实历史**：
`prepare()` 永远返回一个新的消息列表，原 history 保持单向生长。Loop 每轮仍把
所有消息 append 进历史（第 02 章不变量 1）；只是在发给模型那一刻，递上一份
裁剪过的副本。这有两个好处：
    - 不推翻前三章的任何不变量，旧测试全过；
    - 视图可以随时重算（换 keep_recent、换摘要策略都不损原始数据），
      对应生产系统里"Context Editing 是第一方 API 能力、不动你的历史"的方向。

Java 类比：这一层 ≈ 数据库视图（View）—— 底层表（history）不变，
查询时投影出不同列；也像日志压缩（log compaction）—— 原始事件流还在，
但给消费者看的是压缩后的快照。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

from agentlab.kernel.protocol import Message

# 摘要器签名：收一段历史消息，返回摘要文本。
# 教学版用规则函数；生产里这里会是一次 LLM 调用（教案 5.8.2 强调摘要质量
# 由"保留什么"的指令决定）。用 Callable 注入， speculate 不同摘要策略不用改 ContextWindow。
Summarizer = Callable[[list[Message]], str]


def estimate_tokens(text: str) -> int:
    """启发式估算一段文本的 token 数（教学用，不是精确计数）。

    参数：
        text: 任意字符串（消息内容、工具 schema 的 JSON 文本等）
    返回：
        估算的 token 数

    规则：中文字符按 1 字 ≈ 1 token，其余字符按 4 字符 ≈ 1 token。
    为什么这样：主流分词器对中文近乎一字一 token，英文单词约 4 字符一 token。
    用 `(n + 3) // 4` 做整数上取整，避免引入 math 模块，结果可复现。

    生产环境请用 tiktoken / tokenizers 精确计数——这里刻意只用标准库，
    让你先建立"上下文按 token 计费、按 token 分配注意力"的直觉。

    Java 类比：一个粗略的 `text.length() / 4` 估算器，换真正分词器只需替换本函数。
    """
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    others = len(text) - chinese
    return chinese + (others + 3) // 4


def _message_tokens(message: Message) -> int:
    """估算一条 Message 的 token（内容 + 工具调用参数 + 角色标记的小开销）。

    参数：
        message: 一条消息
    返回：
        估算 token 数

    为什么把 tool_calls 也算进去：模型请求工具时 content 常为空，但
    function.arguments 仍是实打实的输入 token，漏算会低估 History 占比。
    """
    total = estimate_tokens(message.content) + 4  # 4 ≈ 角色/分隔符的固定开销
    for call in message.tool_calls:
        # arguments 是 dict，序列化成 JSON 文本再估算（和第 01 章 _to_dict 一致）。
        total += estimate_tokens(json.dumps(call.arguments, ensure_ascii=False)) + 8
    return total


def messages_tokens(messages: Sequence[Message]) -> int:
    """估算一组消息的总 token。列表推导式 + sum ≈ Java Stream.mapToInt().sum()。

    第 06 章把它从私有改成公开：会话记忆层也要统计"裁剪前后省了多少 token"，
    直接复用同一个估算器，保证第 05/06 章的数字口径一致。
    """
    return sum(_message_tokens(m) for m in messages)


# 兼容别名：第 05 章教学笔记里出现过 _messages_tokens 这个名字，保留不破。
_messages_tokens = messages_tokens


@dataclass(frozen=True)
class ContextBreakdown:
    """上下文构成快照：教案 5.2 的五类信息各占多少 token。

    字段：
        system:   System 指令（角色 / 边界 / 策略）—— 越靠前权重越高
        tools:    工具定义 schema（name / description / parameters）
        examples: 少样本示例（第 03 章 PromptLayer 提供）
        history:  消息历史：user / assistant / 工具往返（最快的膨胀源）
        external: 外部数据：检索文档 / API 结果 / 环境信息（第 08 章起）
        total:    五类之和

    frozen=True ≈ Java record：统计结果是不可变快照，算完就不再改。
    """

    system: int
    tools: int
    examples: int
    history: int
    external: int
    total: int

    def ratios(self) -> dict[str, float]:
        """算各类占比（0~1 的浮点数）。

        返回：
            {"system": 0.12, "tools": 0.3, ...}；total 为 0 时全部返回 0.0

        为什么要占比：教案 5.8.1 的关键发现就是"文件读取结果占 96.3%"——
        绝对值看不出问题，占比一眼看出是谁在灌爆窗口。
        """
        if self.total == 0:
            return {key: 0.0 for key in ("system", "tools", "examples", "history", "external")}
        return {
            "system": self.system / self.total,
            "tools": self.tools / self.total,
            "examples": self.examples / self.total,
            "history": self.history / self.total,
            "external": self.external / self.total,
        }


def analyze_context(
    history: Sequence[Message],
    tools: Sequence[dict[str, object]],
    *,
    examples: Sequence[Message] = (),
    external: Sequence[Message] = (),
) -> ContextBreakdown:
    """统计一次推理请求的上下文构成（教案 5.2 的五类）。

    参数：
        history:  当前消息历史（含 system 消息和工具往返）
        tools:    schema 列表，会被序列化成 JSON 文本估算 token
        examples: 少样本示例消息（可选，来自第 03 章 PromptLayer）
        external: 外部注入的消息（可选，第 08 章检索结果走这里）
    返回：
        ContextBreakdown 快照

    分类逻辑：role="system" 归 System，其余历史消息全归 History
    （tool 消息是"工具往返"，本质属于历史）。Tools/Examples/External 由调用方
    显式传入——因为它们可能是没有进 history 的旁路数据。

    Java 类比：一次批处理统计，按 category 分组求和再算百分比。
    """
    system = sum(_message_tokens(m) for m in history if m.role == "system")
    rest = sum(_message_tokens(m) for m in history if m.role != "system")
    tools_tokens = estimate_tokens(json.dumps(list(tools), ensure_ascii=False))
    examples_tokens = messages_tokens(examples)
    external_tokens = messages_tokens(external)
    total = system + rest + tools_tokens + examples_tokens + external_tokens
    return ContextBreakdown(
        system=system,
        tools=tools_tokens,
        examples=examples_tokens,
        history=rest,
        external=external_tokens,
        total=total,
    )


# 被清除的工具结果换成这段占位文本：保留"这里曾有一个结果"的事实，
# 但不再携带原文 token。模型若真需要，可用工具重新获取（教案 5.3 keep 的语义）。
CLEARED_PLACEHOLDER = "[已清除的旧工具结果；如需细节请重新调用对应工具]"


def clear_tool_results(
    history: Sequence[Message], *, keep_recent: int = 2
) -> tuple[list[Message], int]:
    """Tool Clearing：清掉旧的工具结果，只保留最近 N 个（教案 5.3 / 5.8.3）。

    参数：
        history:     原始消息历史（本函数绝不修改它）
        keep_recent: 保留最近几个 tool 结果不清，默认 2；设为 0 则全清
    返回：
        (新消息列表, 被清除的条数)

    为什么不清 assistant 的 tool_calls 消息：协议要求每个工具调用都有对应观察，
    把 role="tool" 的 content 换成占位即可——消息还在、tool_call_id 还在配对，
    只是内容变成低 token 的"已清除"。这正是"保留调用记录"的含义。

    为什么只清 tool 结果：教案 5.8.3 说 Clearing 不处理推理、用户消息，
    且工具结果通常是最大的膨胀源（96.3%）；只动它能拿到大部分收益、风险最小。

    为什么返回新列表而不是原地改：第 02 章不变量 1 要求历史单向生长；
    用 dataclasses.replace 造新 Message（≈ Java 的 copy-with-wither），
    原对象里的 content 一个字都不动。

    Java 类比：stream().map(m -> 若是旧 tool 结果则 withContent(占位) 否则 m).toList()。
    """
    # 先数出总共有几条 tool 消息，算出"从第几条开始清"。
    tool_indices = [i for i, m in enumerate(history) if m.role == "tool"]
    # 前 max(0, len - keep_recent) 条要清；用 set 做 O(1) 成员判断。
    stale = set(tool_indices[: max(0, len(tool_indices) - keep_recent)])

    cleared = 0
    view: list[Message] = []
    for i, message in enumerate(history):
        if i in stale:
            view.append(replace(message, content=CLEARED_PLACEHOLDER))
            cleared += 1
        else:
            view.append(message)  # 原对象直接复用（不可变数据，共享安全）
    return view, cleared


def compact(
    history: Sequence[Message],
    *,
    summarizer: Summarizer,
    keep_recent: int = 4,
    protected_prefix: int = 0,
) -> tuple[list[Message], int]:
    """Compaction：把早期历史蒸馏成一条摘要，塞掉一大段 token（教案 5.3 / 5.8.2）。

    参数：
        history:          原始历史（同样不修改）
        summarizer:       摘要函数，收"要被压缩的那段历史"，返回摘要文本
        keep_recent:      末尾保留几条原文不压（最近的信息召回价值最高）
        protected_prefix: 开头保护几条不压（system + few-shot 示例，静态前缀）
    返回：
        (新消息列表, 被压缩掉的原始消息条数)

    压缩后的结构：
        [受保护的前缀] + [system: "【历史摘要】..."] + [末尾 keep_recent 条]

    为什么摘要用 role="system"：它是给模型的指令性上下文（"以下是此前要点"），
    不是用户新输入；放前缀之后、近期消息之前，符合"静态靠前、动态靠后"。

    为什么第 07 章还会讲三原语：这里只做最小骨架（规则摘要器也能跑），
    真正决定 Compaction 质量的是"保留什么"的指令设计 —— 教案 5.8.2 的探针显示
    高层事实 3/3 存活、冷门细节 0/3 存活。那是第 07 章的主题。

    Java 类比：日志压缩（log compaction）—— 保留最新快照 + 少量近期事件。
    """
    # 切片：受保护前缀 / 可压缩中段 / 近期尾部。三段都是新列表，不动原 history。
    prefix = list(history[:protected_prefix])
    tail_start = max(protected_prefix, len(history) - keep_recent)
    middle = list(history[protected_prefix:tail_start])
    tail = list(history[tail_start:])

    if not middle:
        return list(history), 0  # 没有可压的东西，原样返回副本

    summary = summarizer(middle)
    compacted = [*prefix, Message("system", f"【历史摘要】{summary}"), *tail]
    return compacted, len(middle)


def _rule_summarizer(messages: list[Message]) -> str:
    """默认规则摘要器：提取每类消息的数量和最后一条用户目标（教学占位实现）。

    参数：
        messages: 待压缩的历史片段
    返回：
        一行中文摘要文本

    为什么提供默认实现：让 ContextWindow 开箱即用；但它的保真度很低——
    只留"发生过什么"，不留"具体是什么"。教案 5.8.2 的探针正是教你量化这个损失。
    """
    roles = [m.role for m in messages]
    goal = next((m.content for m in reversed(messages) if m.role == "user"), "")
    return (
        f"此前共 {len(messages)} 条消息"
        f"（user {roles.count('user')} / assistant {roles.count('assistant')} / "
        f"tool {roles.count('tool')}）；用户目标：{goal[:80]}"
    )


@dataclass
class ContextWindow:
    """上下文窗口管理器：把"真实历史"投影成"发给模型的视图"。

    字段：
        max_tokens:     视图 token 软上限；prepare 后估算值会记录下来供观察
        keep_recent:    Clearing 保留最近几个工具结果
        compact_after:  超过该条数才考虑 Compaction；None 表示永不压缩
                        （默认关闭，避免教学演示里摘要影响 Mock 模型的关键词匹配）
        summarizer:     摘要函数，None 时用内置规则摘要器

    Java 类比：视图控制器 / 有配置参数的查询投影器 —— 底层数据不变，
    按配置生成不同的只读视图。所有配置都是构造参数（依赖注入）。
    """

    max_tokens: int = 4000
    keep_recent: int = 2
    compact_after: int | None = None
    summarizer: Summarizer | None = None

    def prepare(
        self, history: Sequence[Message], *, protected_prefix: int = 0
    ) -> ContextView:
        """生成一份发给模型的裁剪视图（本方法绝不修改 history）。

        参数：
            history:          真实历史（单向生长的那份）
            protected_prefix: 开头要保护、不参与压缩的消息条数（system + 示例）
        返回：
            ContextView（含 messages / 清除数 / 压缩数 / 前后 token 估算）

        流程：先 Clearing（永远执行，清旧工具结果）→ 再按需 Compaction
        （仅当 compact_after 设置且消息数超阈值）。两步都返回新列表。

        为什么 Clearing 总执行、Compaction 默认关闭：教案 5.8.5 说 Clearing
        零推理成本、Compaction 要花一次 LLM 调用；教学演示优先零成本路径，
        压缩留到第 07 章配合真实摘要指令展开。
        """
        original_tokens = messages_tokens(history)

        # 第一步：Tool Clearing —— 只换旧 tool 结果的 content，协议结构不变。
        view, cleared = clear_tool_results(history, keep_recent=self.keep_recent)

        # 第二步：可选 Compaction —— 默认关；开了才在消息数超阈值时压缩。
        compacted = 0
        if self.compact_after is not None and len(view) > self.compact_after:
            summarizer = self.summarizer if self.summarizer is not None else _rule_summarizer
            view, compacted = compact(
                view,
                summarizer=summarizer,
                keep_recent=self.keep_recent,
                protected_prefix=protected_prefix,
            )

        return ContextView(
            messages=view,
            cleared=cleared,
            compacted=compacted,
            original_tokens=original_tokens,
            view_tokens=messages_tokens(view),
        )


@dataclass(frozen=True)
class ContextView:
    """一次 prepare 的结果快照：裁剪后的消息 + 可观测的统计。

    字段：
        messages:       发给模型的消息列表（新列表，原 history 不动）
        cleared:        清除了几条旧工具结果
        compacted:      压缩掉了几条原始消息
        original_tokens: 裁剪前估算 token
        view_tokens:    裁剪后估算 token

    frozen=True：快照算完就固定，方便打日志、做断言。
    """

    messages: list[Message] = field(default_factory=list)
    cleared: int = 0
    compacted: int = 0
    original_tokens: int = 0
    view_tokens: int = 0

    @property
    def saved_tokens(self) -> int:
        """省下多少 token（裁剪前 - 裁剪后）。"""
        return self.original_tokens - self.view_tokens


@runtime_checkable
class ContextProvider(Protocol):
    """上下文提供者协议：任何能 prepare() 出 ContextView 的对象都能插进 Loop。

    这是 Python 版的 Java interface，但不要求显式 implements —— 只要方法签名对得上
    就算实现（鸭子类型 / structural typing）。加 @runtime_checkable 后可以用
    isinstance(x, ContextProvider) 在运行时检查。

    为什么要它：AgentLoop 的 context 字段原本写死 ContextWindow 类型。第 06 章的
    MemorySession 也有同形状的 prepare()，改成接受这个协议后，两者可以互换，
    Loop 一行都不用改——这就是"面向接口编程"在 Python 里的落地。
    """

    def prepare(
        self, history: Sequence[Message], *, protected_prefix: int = 0
    ) -> ContextView: ...


def split_prefix_suffix(
    messages: Sequence[Message], *, prefix_len: int
) -> tuple[list[Message], list[Message]]:
    """把消息切成"稳定前缀 / 可变后缀"，对应缓存断点（教案 5.5）。

    参数：
        messages:  完整消息序列
        prefix_len: 前缀条数（通常是 system + 示例的数量）
    返回：
        (前缀列表, 后缀列表)

    为什么切分：Prompt Caching 只在**精确前缀匹配**时命中。静态内容（system、
    示例）放前面、每轮都一字不差；可变内容（用户新输入、工具结果）放后面。
    真实 API 会在两者之间插一个 `prompt_cache_breakpoint` 断点——本项目用
    这个函数把边界显式算出来，让你看到"哪部分能缓存、哪部分每轮都变"。

    Java 类比：把请求拆成 immutable header + mutable body，header 可复用。
    """
    return list(messages[:prefix_len]), list(messages[prefix_len:])


def audit_prefix(transformations: Sequence[object] | None) -> bool:
    """审计一次响应里有没有 prefix_mismatch（教案 5.6 的护栏）。

    参数：
        transformations: 响应的 input_transformations 列表；可以是 SDK 对象或 dict
    返回：
        True 表示发现前缀被改写（坏情况），False 表示干净

    为什么重要：改写早期历史会让服务端丢弃其后已缓存的推理，模型要重做，
    答案质量下降、缓存失效。上线前跑多轮任务扫一遍，看到就定位修掉。

    为什么用 getattr 兼容 dict 和对象：教案 5.6 的原版代码用 getattr 读 SDK
    对象属性；真实响应有时是 dict（手写 HTTP 客户端解析出来的），这里两种都兼容。
    """
    if not transformations:
        return False
    bad = False
    for item in transformations:
        kind = (
            item.get("type")
            if isinstance(item, dict)
            else getattr(item, "type", "")
        )
        if kind == "prefix_mismatch":
            bad = True  # 教学版只返回布尔；生产里会记录到监控指标
    return bad
