"""第 06 章 · 会话记忆 —— 让 Agent 记得久，也记得准。

教案 06 的核心判断：上下文窗口再大也会被未策展的历史淹没，所以"历史怎么处理"
必须被主动管理。两条路线：

1. **Trimming（裁剪）**：保留最近 N 轮，更早的直接丢弃。确定性、零附加调用，
   但长程信息会突然消失。
2. **Summarization（压缩）**：多花一次模型调用，把旧历史蒸馏成摘要。长程连贯，
   但摘要有漂移/丢失风险。

教案 6.5 的结论是两者**正交**：小步增量用 Trimming 控制常态规模，阶段里程碑用
Summarization 蒸馏重要状态。本模块把这两条路线都落成可运行的代码。

本模块覆盖教案 06 的五个可落地要点：
    - 6.2.3 Trimming：`trim()`，按 user 消息锚点整轮保留
    - 6.3.3 里程碑压缩：`LlmSummarizer` 适配器 + `MemorySession.fold_milestone()`
    - 6.3.5 摘要 Prompt 九原则：`build_summary_prompt()` 代码化
    - 6.5 组合策略：`MemorySession.prepare()` 的 Clearing + 滑窗折叠 + 摘要
    - 6.7 HybridSession：本模块的 `MemorySession`（另加 JSON 持久化）

与第 05 章的分工（务必分清，否则会看乱）：
    - `context.py` 是**无状态视图投影器**：每次从完整 history 重算一份裁剪视图，
      自己不记任何东西；
    - 本模块是**有状态记忆管理器**：Session 内部持有累积摘要和"已折叠到第几条"
      的游标，随着对话推进逐步演化。

两者都遵守第 02 章不变量 1：**真实 history 只 append，不改写**。摘要只是视图里的
一条消息，原始逐字历史始终留在 Session.history 里，随时可重算、可审计、可落盘。

Java 类比：Session ≈ 一个带增量快照的状态机（摘要=快照，history=事件流）；
`trim()` ≈ 取事件流的尾部子列表；LlmSummarizer ≈ 一个调外部服务的 Strategy 实现；
`save_json`/`load_json` ≈ 把状态机序列化到磁盘，等价于 Spring 里把会话状态存 Redis，
只是这里用本地 JSON 方便观察。
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agentlab.kernel.context import ContextView, clear_tool_results, messages_tokens
from agentlab.kernel.model import ChatModel
from agentlab.kernel.protocol import Message, ToolCall

# 摘要器签名：收"旧摘要 + 本次要折叠的一段消息"，返回更新后的摘要。
# 教案 6.3.3 的 _summarize(old_summary, fold) 就是这个形状。
# 为什么不用第 05 章的 Summarizer（只收一段消息）：会话记忆是**累积**的，
# 必须把上一轮摘要带进来，否则每次折叠都会丢掉更早的结论。
MemorySummarizer = Callable[[str, Sequence[Message]], str]


# 教案 6.3.5 给出的客服场景固定章节结构（≤200 词的交接摘要）。
# 这些标题本身就是"引导与示例"原则的落地：模型看到章节名就知道该填什么。
DEFAULT_SUMMARY_SECTIONS: tuple[str, ...] = (
    "Product & Environment 产品与环境",
    "Reported Issue 报告的问题",
    "Steps Tried & Results 已尝试步骤与结果",
    "Identifiers 关键标识（订单号 / 工单号 / 设备 ID）",
    "Timeline Milestones 时间线里程碑",
    "Tool Performance Insights 工具表现洞察",
    "Current Status & Blockers 当前状态与阻塞",
    "Next Recommended Step 建议的下一步",
)


def build_summary_prompt(
    *,
    old_summary: str = "",
    fold: Sequence[Message] = (),
    use_case: str = "客服",
    sections: Sequence[str] | None = None,
) -> str:
    """构造摘要 prompt，把教案 6.3.5 的九条原则代码化（6.3.5）。

    参数：
        old_summary: 上一轮累积的摘要；第一次折叠时为空串
        fold:        本次要被摘要替代的那段消息
        use_case:    用例场景（客服 / 研究 / 编码）；决定摘要的组织方式
        sections:    自定义章节标题；None 时用 DEFAULT_SUMMARY_SECTIONS
    返回：
        可直接作为一条 user 消息发给模型的 prompt 文本

    九条原则里能靠 prompt 文本落地的七条：
        1. 里程碑 + 分块组织 → 固定章节标题，不写成长段落
        2. 用例特定性       → use_case 与 sections 参数（客服≠研究≠编码）
        3. 矛盾检查         → 明令不得与自身/系统指令/工具定义冲突
        4. 时间戳与时间流   → 按发生顺序记录，被取代信息标 Superseded:
        5. 工具性能洞察     → 记录哪些调用有效，避免重复失败调用
        6. 引导与示例       → 章节名本身就是给模型的填充示例
        7. 幻觉控制         → 不确定内容必须标 UNVERIFIED
    剩下两条靠工程手段落地：模型选择由 LlmSummarizer 注入的 model 决定；
    摘要质量由教案 6.3.6 的评估技术（基线对比 / Transcript Replay）测出来。

    Java 类比：一个按模板拼字符串的 PromptBuilder，章节列表是可注入的配置。
    """
    chosen = list(sections) if sections is not None else list(DEFAULT_SUMMARY_SECTIONS)
    # "\n".join(...) 把章节列表拼成多行文本，等价于 Java String.join("\n", list)。
    section_text = "\n".join(f"- {name}" for name in chosen)
    history_text = "\n".join(f"{message.role}: {message.content}" for message in fold)

    lines = [
        f"你是一名资深{use_case}专家，正在把案件交接给下一位同事。",
        "请把对话压缩为高保真摘要，严格按以下章节组织，总长度不超过 200 字：",
        section_text,
        "",
        "规则：",
        "1. 矛盾检查：不得与自身、系统指令、工具定义冲突；发现矛盾就明确写出。",
        "2. 时间流：按事件发生顺序记录；被后续信息取代的条目标 Superseded:。",
        "3. 幻觉控制：不确定的内容标 UNVERIFIED，绝不编造事实或标识。",
        "4. 工具表现：记录哪些工具调用有效、为什么有效，避免重复失败调用。",
        "5. 只做提炼与交接，不改写或评价既有事实。",
        "",
        f"旧摘要：\n{old_summary or '（无）'}",
        f"新增对话：\n{history_text or '（无）'}",
        "",
        "请输出更新后的摘要。",
    ]
    return "\n".join(lines)


def rule_memory_summarizer(old_summary: str, fold: Sequence[Message]) -> str:
    """默认规则摘要器：不调用模型，按固定章节拼出高保真摘要（教学占位实现）。

    参数：
        old_summary: 之前累积的摘要（第一次折叠时是空串）
        fold:        本次要被折叠掉的那段消息
    返回：
        更新后的摘要文本

    这里刻意落实教案 6.3.5 的摘要原则中能用规则实现的四条：
        - 里程碑：记录本段发生了多少消息、角色分布
        - 分块组织：用换行分节，不写成长段落
        - 工具性能洞察：记录观察到几条工具结果，避免下次重复调用
        - 幻觉控制：显式标注 UNVERIFIED，提醒"规则摘要不做事实核验"

    想看真正的模型摘要，把 summarizer 换成 LlmSummarizer 即可（6.3.3），
    Session 的其它逻辑一行都不用改——这就是"依赖注入"的价值。

    Java 类比：一个不需要外部服务的 SummaryStrategy 默认实现。
    """
    roles = Counter(m.role for m in fold)
    # reversed() 从最新往回找，拿到的是本段里最近的用户目标（教案 6.3.5 的"里程碑"）。
    goal = next((m.content for m in reversed(fold) if m.role == "user"), "")
    tool_results = sum(1 for m in fold if m.role == "tool")

    distribution = (
        f"user {roles['user']} / assistant {roles['assistant']} / tool {roles['tool']}"
    )
    sections = [
        old_summary.strip() if old_summary else "",
        f"里程碑：折叠 {len(fold)} 条消息（{distribution}）",
        f"用户目标：{goal[:80]}" if goal else "",
        f"工具表现：本段有 {tool_results} 条观察结果",
        "不确定项：UNVERIFIED（规则摘要器不做事实核验）",
    ]
    # 用生成器过滤空节，避免旧摘要为空时出现开头空行。
    return "\n".join(section for section in sections if section)


@dataclass(frozen=True)
class LlmSummarizer:
    """模型摘要器：把 ChatModel 适配成 MemorySummarizer（教案 6.3.3 / 6.3.4）。

    字段：
        model:    任何 ChatModel 实现；可换小模型做摘要、大模型做主 Agent（原则 9）
        use_case: 场景名，填进 prompt 的"资深 XX 专家"角色
        sections: 自定义摘要章节；None 用教案 6.3.5 的客服默认结构

    为什么要一个适配器类而不是直接写函数：ChatModel.chat() 收的是消息列表，
    MemorySummarizer 收的是 (旧摘要, 消息段)。这个 __call__ 把两种协议接起来，
    同时给调用方一个可配置的对象——Java 里就是 Adapter + Strategy 的组合。

    frozen=True ≈ record：配置一旦建好不改；换策略就新建一个实例。
    """

    model: ChatModel
    use_case: str = "客服"
    sections: Sequence[str] | None = None

    def __call__(self, old_summary: str, fold: Sequence[Message]) -> str:
        """折叠时被调用：拼摘要 prompt → 额外调一次模型 → 返回摘要文本。

        参数：
            old_summary: 累积摘要（作为 prompt 的输入，不是系统消息）
            fold:        本次要压缩掉的那段消息
        返回：
            模型给出的摘要文本

        为什么 tools 传空列表：摘要是一次"只整理不复述"的独立调用，
        绝不能让摘要模型又发起工具调用——那会把递归引回 Agent Loop。
        """
        prompt = build_summary_prompt(
            old_summary=old_summary, fold=fold, use_case=self.use_case, sections=self.sections
        )
        response = self.model.chat([Message("user", prompt)], [])
        return response.message.content


def trim(
    history: Sequence[Message], *, max_turns: int, protected_prefix: int = 0
) -> tuple[list[Message], int]:
    """Trimming：按"用户消息"作为轮次边界，只保留最近 max_turns 轮（教案 6.2.3）。

    参数：
        history:          原始历史（本函数绝不修改它）
        max_turns:        保留最近几轮；一轮 = 一条 user 消息 + 它后面所有 assistant/tool
        protected_prefix: 开头几条不受裁剪（通常是 system 指令 + 少样本示例）
    返回：
        (裁剪后的新列表, 丢掉了几条消息)

    为什么用 user 消息当锚点：如果只按消息条数切，可能把"用户提问"切掉、只留下
    它的工具结果——模型会看到一段没有来由的观察。以 user 为边界能保证每个体轮
    完整：从最早保留的 user 开始，后面 assistant/tool 全部一起留下。

    为什么 protected_prefix 默认 0：纯 trim 的语义就是"从某条 user 开始整体保留"。
    但真实请求常有 system 前缀，所以留了参数让你保护它——这与第 05 章
    ContextWindow.prepare(protected_prefix=...) 是同一个概念。

    Java 类比：findLastIndexOfUser() 后 subList(keepFrom, size)，
    再在前面拼回一个不可变 header。
    """
    if max_turns < 1:
        raise ValueError(f"max_turns 必须 >= 1，收到 {max_turns}")

    # 先把受保护前缀摘出来，剩下的才是可以裁剪的正文。
    prefix = list(history[:protected_prefix])
    body = history[protected_prefix:]

    # 列表推导式：找出正文里所有 user 消息的下标（第 05 章已讲过 i / m / enumerate）。
    user_indices = [i for i, m in enumerate(body) if m.role == "user"]
    if len(user_indices) <= max_turns:
        return [*prefix, *body], 0  # 轮数不够，原样返回副本

    # 倒数第 max_turns 条 user 的下标，就是从哪里开始保留。
    # Java 等价：userIndices.get(userIndices.size() - maxTurns)。
    keep_from = user_indices[-max_turns]
    return [*prefix, *body[keep_from:]], keep_from


def message_to_dict(message: Message) -> dict[str, object]:
    """把一条 Message 转成可 JSON 序列化的 dict（落盘用）。

    参数：
        message: 任意消息，含 tool_calls 的那种也没问题
    返回：
        json.dump 能直接吃下的字典

    为什么要自己写：dataclass 没有内置序列化；pydantic 有 model_dump，但 kernel
    层刻意只用标准库。这里手写一遍，你就知道框架那行 model_dump() 替你做了什么。
    """
    return {
        "role": message.role,
        "content": message.content,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ],
        "tool_call_id": message.tool_call_id,
    }


def message_from_dict(data: dict[str, object]) -> Message:
    """从 dict 重建 Message（读盘用），可选字段缺失时给默认值。

    参数：
        data: message_to_dict() 产出的字典（或手写的历史 JSON）
    返回：
        新的 Message 实例

    用 .get() 而不是 []：老版本 JSON 可能缺 tool_calls / tool_call_id 字段，
    .get() 返回 None/默认，不会 KeyError 炸掉整个恢复流程（边界处理习惯）。
    """
    raw_calls = data.get("tool_calls", [])
    calls = [
        ToolCall(
            id=str(call["id"]),
            name=str(call["name"]),
            arguments=dict(call["arguments"]),
        )
        for call in raw_calls
    ]
    return Message(
        role=str(data["role"]),  # type: ignore[arg-type]
        content=str(data.get("content", "")),
        tool_calls=calls,
        tool_call_id=data.get("tool_call_id"),  # type: ignore[arg-type]
    )


@dataclass
class MemorySession:
    """有状态会话记忆：近期逐字保留 + 早段折叠成摘要 + 可落盘恢复。

    字段：
        max_recent:       视图里最多保留几条近期消息；超出的最老部分折进摘要
        keep_recent:      Tool Clearing 保留最近几条工具结果（复用第 05 章）
        protected_prefix: 开头几条静态消息永不折叠（system + 示例）
        summarizer:       折叠策略，默认规则摘要器；可注入 LlmSummarizer 调模型
        summary:          累积摘要（有状态的核心）
        history:          真实历史，只 append（第 02 章不变量 1）
        folded_count:     游标：history 前几条已被摘要覆盖，不再随视图带出
        fold_count:       折叠发生过几次，纯观测指标

    为什么 add() 不负责折叠：教案 6.7 的 HybridSession 在 add() 里 fold，
    但那会让"写历史"和"裁剪视图"耦合。本项目把折叠放在 prepare()/context()——
    只在"要发给模型"那一刻发生，与第 05 章"裁剪只发生在视图"完全一致。

    Java 类比：一个持有快照的会话状态机。history 是事件流，summary 是增量快照，
    folded_count 是快照对应的消费位点（类似 Kafka consumer offset）。
    """

    max_recent: int = 8
    keep_recent: int = 2
    protected_prefix: int = 0
    summarizer: MemorySummarizer = field(default_factory=lambda: rule_memory_summarizer)
    summary: str = ""
    history: list[Message] = field(default_factory=list)
    folded_count: int = 0
    fold_count: int = 0

    def add(self, message: Message) -> None:
        """追加一条消息到真实历史；本方法只 append，不做任何裁剪。

        参数：
            message: 新增的消息（user / assistant / tool 都行）
        返回：
            None（≈ Java 的 void）

        保持 add() 纯粹是为了不变量 1：真实历史永远单向生长。
        折叠由 context()/prepare() 在发模型前触发，随时可以换策略重算。
        """
        self.history.append(message)

    def _fold(self, fold: Sequence[Message]) -> None:
        """内部方法：把一段消息折进摘要，并累计折叠次数。

        参数：
            fold: 要被摘要替代的那段消息（非空才有意义）
        下划线前缀是 Python 的"内部使用"约定（Java 的 private 靠自觉）。
        """
        if not fold:
            return
        # 把旧摘要一起传进去，才能做"增量摘要"而不是每次从头重写。
        self.summary = self.summarizer(self.summary, fold)
        self.fold_count += 1

    def fold_milestone(self, label: str) -> int:
        """显式里程碑压缩：把当前所有未折叠的消息一次性蒸馏进摘要（教案 6.5）。

        参数：
            label: 阶段名，如"锁定根因"；会写进摘要作为时间线锚点
        返回：
            本次折叠了几条消息（0 表示没有可折的）

        什么时候用：完成一个有意义阶段（修完 bug、确认方案、交接给另一个 Agent）
        就调一次。与 prepare() 里的"滑窗自动折叠"配合——小步裁剪控常态，
        里程碑压缩保长程，这正是教案 6.5 推荐的组合。

        注意：label 是**元数据标注**，不是改写压缩产物本身。教案 6.3.3 强调
        压缩产物要原样透传；这里只在摘要末尾追加阶段名，不动模型生成的事实内容。
        """
        start = max(self.folded_count, self.protected_prefix)
        fold = list(self.history[start:])
        if not fold:
            return 0
        self._fold(fold)
        self.folded_count = len(self.history)
        if label:
            # 里程碑标签是"时间流"的低成本替代：让后续推理知道事件先后。
            self.summary = f"{self.summary}\n里程碑[{label}]"
        return len(fold)

    def _summary_message(self) -> Message:
        """把当前摘要包成一条 system 消息，供视图拼装。

        为什么用 system：摘要是给模型的指令性上下文（"以下是此前要点"），
        不是用户新输入；与第 05 章 compact() 的选择一致。
        """
        return Message("system", f"[早段摘要]\n{self.summary}")

    def prepare(
        self, history: Sequence[Message], *, protected_prefix: int = 0
    ) -> ContextView:
        """生成发给模型的记忆视图；签名与 ContextWindow.prepare() 一致。

        参数：
            history:          真实历史（Loop 传进来的那份，本方法不修改）
            protected_prefix: 调用方算出的静态前缀条数（system + 示例）
        返回：
            ContextView（messages / cleared / compacted / token 统计）

        签名一致的意义：AgentLoop 的 context 字段接受任何有 prepare() 的对象
        （Java 的接口 / Python 的 Protocol），所以第 05 章的 ContextWindow 和
        本章的 MemorySession 可以互换，Loop 一行都不用改。

        流程三步：
            1. Tool Clearing（复用 ch05）—— 旧工具结果换占位，零推理成本
            2. 滑窗折叠 —— 超出 max_recent 的最老消息折进摘要（有状态）
            3. 拼装视图 —— [静态前缀] + [摘要] + [近期原文]
        """
        original_tokens = messages_tokens(history)

        # 1) 清旧工具结果：条数不变，所以索引仍与原 history 对齐。
        visible, cleared = clear_tool_results(history, keep_recent=self.keep_recent)

        # 取两边算出的保护前缀的较大值：Session 自带配置 + Loop 传进来的 prompt 前缀。
        keep_prefix = max(protected_prefix, self.protected_prefix)
        static_prefix = list(visible[:keep_prefix])

        # 2) 滑窗折叠：只折"尚未被摘要覆盖"且"超出近期窗口"的那一段。
        start = max(self.folded_count, keep_prefix)
        fold_end = max(start, len(visible) - self.max_recent)
        folded = 0
        if fold_end > start:
            self._fold(visible[start:fold_end])
            self.folded_count = fold_end  # 游标前移，避免同一批消息被重复摘要
            folded = fold_end - start

        # 3) 拼装：静态前缀最前（缓存友好），摘要居中，近期原文最后。
        messages = list(static_prefix)
        if self.summary:
            messages.append(self._summary_message())
        messages.extend(visible[max(self.folded_count, keep_prefix) :])

        return ContextView(
            messages=messages,
            cleared=cleared,
            compacted=folded,
            original_tokens=original_tokens,
            view_tokens=messages_tokens(messages),
        )

    def context(self) -> list[Message]:
        """基于 Session 自己的 history 生成视图（手动使用时的便捷入口）。

        返回：
            发给模型的消息列表

        等价于 prepare(self.history).messages。教案 6.7 的 HybridSession.context()
        就是这个角色，但这里复用 prepare()，保证手动用法与 Loop 用法口径一致。
        """
        return self.prepare(self.history).messages

    def save_json(self, path: str | Path) -> Path:
        """把会话状态写到 JSON 文件，进程重启后可恢复。

        参数：
            path: 目标文件路径（字符串或 pathlib.Path）
        返回：
            实际写入的 Path 对象

        存了什么：配置 + 摘要 + 折叠游标 + 完整 history + UTC 时间戳。
        不存 summarizer：函数是运行时对象，无法序列化；load 后用默认策略，
        生产里应该存"策略名"再查表重建（与工具注册表同一个思路）。

        Java 类比：ObjectMapper.writeValue(file, sessionState)，
        但这里手写转换，顺便看清 Jackson 帮你省掉了什么。
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "saved_at": datetime.now(UTC).isoformat(),
            "config": {
                "max_recent": self.max_recent,
                "keep_recent": self.keep_recent,
                "protected_prefix": self.protected_prefix,
            },
            "summary": self.summary,
            "folded_count": self.folded_count,
            "fold_count": self.fold_count,
            "history": [message_to_dict(m) for m in self.history],
        }
        # ensure_ascii=False：中文摘要原样写盘，别变成 \uXXXX 难以阅读。
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> MemorySession:
        """从 JSON 文件恢复会话状态（classmethod：第一个参数收的是类本身）。

        参数：
            path: save_json() 写出的文件路径
        返回：
            恢复出来的 MemorySession

        为什么用 @classmethod 而不是 @staticmethod：要在函数里调用 cls(...) 构造
        当前类的实例；子类继承这个方法时会自动构造子类，不需要改写类名。
        Java 类比：public static MemorySession fromJson(Path) 工厂方法。
        """
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        config = payload.get("config", {})
        session = cls(
            max_recent=config.get("max_recent", 8),
            keep_recent=config.get("keep_recent", 2),
            protected_prefix=config.get("protected_prefix", 0),
        )
        session.summary = payload.get("summary", "")
        session.folded_count = payload.get("folded_count", 0)
        session.fold_count = payload.get("fold_count", 0)
        session.history = [message_from_dict(item) for item in payload.get("history", [])]
        return session
