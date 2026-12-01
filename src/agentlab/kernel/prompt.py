"""第 03 章 · 提示词层 —— 给 Loop 定行为边界。

纯 Loop 只知道"模型说什么就做什么"：没有角色、没有约束、没有输出规范，
行为不可控。这一章在 Loop 外面包一层"行为边界"：

1. System Prompt（稳定指令层）：角色与目标 / 工作方式 / 边界 / 输出规范
   的四段结构，用 Markdown 分节组织（教案 3.2）。
2. Few-shot 示例（少样本）：2-5 个高质量示例胜过堆 20 条 if-else 规则
   （教案 3.3）。示例放在用户特定信息之前。
3. 静态放前、动态放后：system 和示例每次都一样（可命中提示缓存），
   只有最后一条 user 消息随问题变化。这是 Context Engineering 的起点。

三个不变量仍然成立：本层不改模型/工具协议，只在 run() 启动历史时
多塞几条消息；历史依旧单向生长，终止依旧由模型决定。

Java 类比：这一层像"请求模板 + 模板方法"——把每次请求都要带的固定头部
（system + examples）集中声明，业务参数（question）最后注入。
"""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.kernel.protocol import Message, ToolCall


@dataclass(frozen=True)
class PromptLayer:
    """提示词层：静态 system + few-shot 示例，动态 user 放最后。

    frozen=True 让实例不可变且可哈希（≈ Java record）。为什么不可变：
    system 和示例是"每次请求都一样的固定头部"，如果谁都能改它，
    缓存就失效、行为也不可预测——这是教案 3.2 "保持稳定"原则在代码里的体现。

    字段：
        system:   system prompt 全文，承载稳定指令（角色/边界/工作流/输出）
        examples: 少样本示例消息序列；用 tuple 而非 list 保证不可变，
                  否则 frozen 只挡住"换字段"，挡不住"往列表里 append"
    """

    system: str
    examples: tuple[Message, ...] = ()

    def build_messages(self, question: str) -> list[Message]:
        """组装本轮历史起点：静态在前，动态在后。

        参数：
            question: 用户本轮问题，作为最后一条 user 消息（唯一动态部分）
        返回：
            完整历史列表：[system, ...examples..., user]

        Java 类比：等价于 List.of(system, ...examples, user) 构造一个新列表。
        为什么每次都造新列表：Loop 会在历史里单向 append，如果复用同一个列表，
        上一轮的观察会污染下一轮——这正是 ch01 "可变默认值共享"坑的另一种形态。
        """
        messages = [Message("system", self.system)]  # 静态 1：system 永远在第一位
        messages.extend(self.examples)  # 静态 2：示例紧随其后 ≈ Java addAll
        messages.append(Message("user", question))  # 动态：用户问题放最后
        return messages


def build_system_prompt(
    role: str,
    goal: str,
    workflow: tuple[str, ...],
    boundaries: tuple[str, ...],
    output: str,
) -> str:
    """按教案 3.2 的四段结构拼装 system prompt。

    参数：
        role:       角色，回答"你是谁"
        goal:       目标，回答"帮用户完成什么"
        workflow:   工作方式，有序步骤（第一步做什么、何时收敛）
        boundaries: 行为边界，"绝不要做"的硬约束
        output:     输出规范，格式/语言/简洁程度
    返回：
        Markdown 分节文本，模块级 system 消息用

    为什么分节：教案 3.2 说 XML 标签或 Markdown 标题能提升可读性与遵循度。
    Java 类比：像用 StringBuilder 按固定模板拼一段配置文本，只是这里
    用 "\n".join(...) 一次成型——比循环 append 更简洁。

    注意 enumerate(workflow, 1) 的第二个参数是起始序号：Java 的 for 下标
    从 0 开始，Python 这里直接从 1 编号，省掉 +1。
    """
    lines = [
        f"你是 {role}。你的目标是帮助用户完成 {goal}。",
        "",
        "## 工作方式",
        *(f"{step}. {text}" for step, text in enumerate(workflow, 1)),
        "",
        "## 边界",
        *(f"- {item}" for item in boundaries),
        "",
        "## 输出",
        f"- {output}",
    ]
    # 生成器展开：*(...) 把生成器产出的每一项塞进列表，类似 Java 的 addAll。
    return "\n".join(lines)


def default_prompt() -> PromptLayer:
    """工厂：造一个贴合本项目工具（计算器 + 时间）的默认提示词层。

    返回：
        带四段 system prompt 和一个纯文本 few-shot 示例的 PromptLayer

    教学取舍：默认示例故意用纯文本问答，不含 role="tool" 消息。
    因为 MockChatModel 会把历史里所有 tool 消息都当"本轮观察"收集
    （见 model.py），示例里的 tool 消息会混进回答。真实模型能区分
    示例与当前轮，教学假大脑不能——这是它的局限，不是提示词层的问题。
    想看完整工具往返示例，用 tool_use_example_prompt()。
    """
    system = build_system_prompt(
        role="一个严谨的计算与时间助手",
        goal="准确回答用户的计算与时间查询问题",
        workflow=(
            "先理解用户要计算什么或查询什么",
            "需要外部信息时，使用提供的工具按需获取，不要凭空臆造",
            "拿到工具结果后，给出简洁明确的答案",
        ),
        boundaries=(
            "绝不要臆造工具没有返回的数据",
            "表达式非法或工具失败时，如实说明而不是猜测",
        ),
        output="使用中文；力求简洁；附上计算依据",
    )
    # 一个高质量示例：示范"简洁作答"，胜过写十条"要简洁"的规则。
    examples: tuple[Message, ...] = (
        Message("user", "2 加 2 等于几？"),
        Message("assistant", "4。"),
    )
    return PromptLayer(system=system, examples=examples)


def tool_use_example_prompt() -> PromptLayer:
    """教案 3.3 的少样本示例：完整展示"何时该用工具"的一次往返。

    返回：
        带工具往返示例的 PromptLayer（教学材料，默认演示不启用）

    示例覆盖四步：user 提问 → assistant 发起 tool_calls → tool 观察
    → assistant 最终回答。这正是 Agent Loop 每轮走的路径，让模型
    看一遍就知道"遇到天气类问题该调工具，而不是张口就答"。

    为什么默认不用：见 default_prompt() 的说明——Mock 会误收示例里的
    tool 消息。真实 Agent 项目里这类示例是标配，用真模型时即可启用。
    """
    system = build_system_prompt(
        role="一个会用工具的天气助手",
        goal="帮用户查询天气并给出穿着建议",
        workflow=("需要实时信息时先查工具", "基于工具结果作答"),
        boundaries=("不要臆造未查询到的天气",),
        output="中文，一句话回答并给出建议",
    )
    # 一个示例就是一串消息；顺序严格按协议：工具结果必须紧跟发起它的调用。
    example: tuple[Message, ...] = (
        Message("user", "北京今天热不热？"),
        Message(
            "assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="ex_1", name="get_weather", arguments={"city": "Beijing"}
                )
            ],
        ),
        Message(
            "tool",
            content='{"city":"Beijing","temperature":30}',
            tool_call_id="ex_1",
        ),
        Message("assistant", "北京今天 30°C，偏热，建议穿短袖。"),
    )
    return PromptLayer(system=system, examples=example)
