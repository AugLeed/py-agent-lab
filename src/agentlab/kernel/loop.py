"""第 02 章 · 最小 Agent Loop —— Agent 的心跳。

模型说 → 执行工具 → 观察回填 → 再问模型，循环到模型自己停下来。

三个不变量（后面每一章都在这颗心跳上包能力，不会推翻它们）：

1. **历史单向生长**：每轮只 append，不改写已有消息（改写会破坏缓存与推理保留）。
2. **终止由模型决定**：模型不再发起 tool_calls 才算收敛；max_steps 只是防失控的保险丝。
3. **工具结果是观察**：role="tool" 的独立消息，不是普通文本；对你是日志，对模型是下一轮
   唯一的外部新信息。

Java 类比：这里的 AgentLoop 像一个模板方法——run() 固定了流程骨架，
model 与 tools 通过构造参数注入（策略模式），on_event 是观察者回调。
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from agentlab.kernel.model import ChatModel
from agentlab.kernel.prompt import PromptLayer
from agentlab.kernel.protocol import Message, ToolCall

# 函数是一等公民：类型别名让"工具处理器"这个签名有名字，便于注解和复用。
# Callable[[参数...], 返回] 是函数签名的类型写法（对标 Java 的 Function/BiConsumer）。
# ToolFn：收一个参数字典，返回观察字符串 —— get_time / calculate 都是这个签名。
ToolFn = Callable[[dict[str, Any]], str]
# EventHook：收事件名和载荷字典，什么都不返回（None ≈ Java 的 void）—— demo 里的 log 是这个签名。
EventHook = Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True)
class ToolSpec:
    """工具规格：元数据 + 处理函数。

    一个"工具"在数据上就是四件事：叫什么、干什么、参数长什么样、怎么执行。
    frozen=True 让实例不可变且可哈希，≈ Java 的 record —— 适合当配置数据。

    字段：
        name:        工具名，模型按这个名字发起调用，也是注册表的 key
        description: 给模型看的说明，写进 tools schema 帮它决定用不用
        parameters:  JSON Schema 格式的参数定义（第 04 章展开）
        handler:     真正执行的函数，签名必须符合 ToolFn
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolFn

    def as_schema(self) -> dict[str, Any]:
        """把规格转成 OpenAI tools 协议要求的 dict 结构。

        Java 类比：DTO → API 请求体的转换方法（model_dump 的手写版）。
        为什么要套两层（type + function）？这是 OpenAI function calling 的历史格式，
        第 04 章会讲 schema 的细节；这里只要知道"模型靠它知道有哪些工具可用"。
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolRegistry:
    """工具注册表：按名字存工具，负责安全分派。

    Java 类比：一个 Map<String, Tool> + 统一的执行入口，类似策略模式 + 门面。
    关键设计：dispatch 永远返回字符串，绝不抛异常——工具的失败是"观察"，
    不是"程序崩溃"。模型读到错误文本后有机会自己换工具或改参数（自愈）。

    字段：
        _tools: 名字 → 规格的映射；下划线开头表示"内部用"，是 Python 的约定（无真正的 private）
    """

    _tools: dict[str, ToolSpec] = field(default_factory=dict)
    # 为什么用 field(default_factory=dict) 而不是 = {}：后者在定义时只建一次，
    # 所有实例共享同一个字典（Java 里字段初始化在 new 时执行，Python 不是）。

    def register(self, spec: ToolSpec) -> None:
        """注册一个工具：按名字放进字典，同名会被后者覆盖。

        Java 类比：map.put(spec.name(), spec)；返回 None 相当于 void。
        """
        self._tools[spec.name] = spec

    def schemas(self) -> list[dict[str, Any]]:
        """导出全部工具的 schema，交给模型当"工具清单"。

        列表推导式 = Java Stream 的 map().toList()：对每个 spec 调一次 as_schema()。
        每次调用都重新生成，保证给模型的永远是最新的注册表内容。
        """
        return [spec.as_schema() for spec in self._tools.values()]

    def dispatch(self, call: ToolCall) -> str:
        """执行模型请求的一个工具调用，把结果（含错误）统一转成字符串。

        参数：
            call: 模型发来的工具调用，含 name 和 arguments 字典
        返回：
            工具输出字符串；未知工具或执行异常时返回错误描述字符串

        Java 类比：Controller 的统一异常处理入口 —— 异常在边界被转成响应体，
        不会冒泡到最外层把整个请求打挂。
        """
        spec = self._tools.get(call.name)  # dict.get 缺键返回 None，不抛 KeyError
        if spec is None:
            return f"错误：未知工具 {call.name}"
        try:
            return spec.handler(call.arguments)
        except Exception as exc:  # noqa: BLE001 - 边界处兜住所有异常，转成观察
            # 为什么不 re-raise：异常往上抛会终止整个 Loop；模型需要看到错误才能自愈。
            # BLE001 是 ruff 的"不要捕获过宽异常"规则，这里是有意为之，所以加 noqa 豁免。
            return f"错误：工具 {call.name} 执行失败：{exc}"


@dataclass
class AgentLoop:
    """最小智能体循环：把模型、工具、事件拼成一台"心跳机"。

    Java 类比：模板方法模式 —— run() 是固定的算法骨架，
    model 和 tools 通过构造器注入（策略），on_event 是观察者（Observer）回调。

    字段：
        model:     大脑，任何实现 ChatModel 的对象（Mock 或真的）
        tools:     可用的工具注册表
        max_steps: 步数上限，只是防失控的保险丝，不是正常终止条件
        on_event:  事件回调；None 表示没人订阅，_emit 会变成空操作
        prompt:    第 03 章加的行为边界层；None 表示不注入 system/示例，
                   历史从裸 user 消息开始（保持第 02 章的行为）
    """

    model: ChatModel
    tools: ToolRegistry
    max_steps: int = 8
    on_event: EventHook | None = None
    prompt: PromptLayer | None = None

    def _emit(self, event: str, **payload: Any) -> None:
        """发一个事件给订阅者（如果有）。

        参数：
            event:   事件名，如 "model_response" / "tool_result"
            **payload: 任意关键词参数，会被收集成一个 dict —— 这就是 EventHook 的第二个参数
        下划线开头表示内部方法，外部一般不直接调。
        """
        if self.on_event is not None:
            self.on_event(event, payload)

    def run(self, goal: str) -> str:
        """跑完一轮完整对话，返回给用户看的最终回答。

        参数：
            goal: 用户的目标（本轮的第一条 user 消息）
        返回：
            模型的最终文本回答，或触发保险丝时的提示

        五步骨架（对应教案 2.2 的 Observe → Think → Act → Observe → Deliver）：
            构造初始历史 → 问模型 → 模型消息入史 → 执行工具并回填观察 → 收敛判定
        """
        # 起点：配了提示词层就从 [system, ...examples, user] 开始（第 03 章），
        # 没配就退回裸 [user]（第 02 章行为）。后面只会 append，绝不回头改写——
        # system 与示例一旦入史就固定，正是"静态放前、动态放后"的落点。
        history: list[Message] = (
            self.prompt.build_messages(goal)
            if self.prompt is not None
            else [Message("user", goal)]
        )

        # range(1, max_steps+1) 生成 1..max_steps
        # Java 等价：for (int step = 1; step <= max_steps; step++)
        for step in range(1, self.max_steps + 1):
            # 1) 推理：把完整历史和工具清单一起交给模型。
            #    历史每轮都整体重发，所以上下文会越滚越大 —— 这是 ch05 要解决的课题。
            response = self.model.chat(history, self.tools.schemas())
            self._emit(
                "model_response",
                step=step,
                finish_reason=response.finish_reason,
                tool_calls=[call.name for call in response.message.tool_calls],
            )

            # 2) 模型的这条消息本身也要进历史——单向生长的第一步。
            #    即使它只是请求工具（content 为空），这条 assistant 消息也必须留着，
            #    否则下一轮模型看不到自己说过要调什么工具，协议就断了。
            history.append(response.message)

            # 3) 收敛判定：模型不再请求工具 = 它自己决定交付答案。
            #    两个条件都要满足：finish_reason 是 tool_calls 且确实有调用。
            #    保险丝（for 循环上限）只是兜底，不是正常的退出方式。
            if response.finish_reason != "tool_calls" or not response.message.tool_calls:
                self._emit("final", step=step, answer=response.message.content)
                return response.message.content

            # 4) 行动 + 观察：逐个执行工具，结果作为 role="tool" 消息回填。
            #    一次可能有多个工具调用，必须每个都回填，且 tool_call_id 对应上。
            for call in response.message.tool_calls:
                observation = self.tools.dispatch(call)
                history.append(
                    # tool_call_id 把"这条观察"和"那次调用"配对（之前讲过的字段）。
                    Message(role="tool", content=observation, tool_call_id=call.id)
                )
                self._emit(
                    "tool_result", step=step, name=call.name, observation=observation
                )
            # 5) 下一轮循环：带着变长的 history 再次问模型，观察成为它唯一的外部新信息。

        # 保险丝：只有模型失控、一直请求工具才会走到这里，正常收敛不会触发。
        self._emit("max_steps", steps=self.max_steps)
        return f"达到最大步数（{self.max_steps}），任务未完成"


# ---- 本章的演示工具（第 04 章会把工具层独立成 tool.py 并扩展） ----

# 允许出现的运算符白名单：dict[type, 函数]。
# 为什么不直接 eval()：eval 能执行任意代码（__import__ 等），这里是 Agent 工具，
# 参数来自模型输出，必须用白名单把"能做的事"缩到最小。
_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    """递归求值一个 AST 节点，只认数字和四则运算。

    参数：
        node: ast.parse 产出的语法树节点（表达式、常量、二元运算、一元运算）
    返回：
        计算结果（统一转成 float）

    Java 类比：手写一个极小的表达式解释器 —— 每种节点类型一个分支，
    不认识的节点一律拒绝（fail closed）。这就是"白名单"安全模型。
    """
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)  # 最外层包装，取里面的真正表达式
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)  # 数字字面量：递归的终止条件
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        # 从白名单字典里取出对应的 operator 函数，对左右子树分别递归求值。
        return _BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"不支持的表达式节点：{type(node).__name__}")


def calculate(args: dict[str, Any]) -> str:
    """计算器工具：解析并求值四则运算表达式。

    参数：
        args: 必须含 "expression" 键，值为字符串，如 "(1+2)*3"
    返回：
        结果字符串；解析/求值失败时返回 "计算失败：..." 而不是抛异常

    符合 ToolFn 签名，所以可以直接塞进 ToolSpec.handler。
    为什么异常在这里就转成字符串：dispatch 也会兜底，但工具自己先兜住，
    错误信息更贴业务（"计算失败"比泛泛的"执行失败"对模型更有用）。
    """
    expression = str(args.get("expression", ""))
    try:
        value = _eval_node(ast.parse(expression, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return f"计算失败：{exc}"
    return f"{value:g}"  # :g 让 9.0 显示成 9，不出现科学计数法


def get_time(args: dict[str, Any]) -> str:
    """时间工具：返回当前日期时间。

    参数：
        args: 留着不用 —— 但必须声明这个参数，否则不符合 ToolFn 签名，
              dispatch 调用时传了两个参数（其实这里只传一个）会报 TypeError。
    返回：
        格式化后的当前时间字符串
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_default_registry() -> ToolRegistry:
    """工厂函数：造一个装好两个演示工具的注册表，保证开箱即跑。

    Java 类比：静态工厂方法 —— 把"怎么组装默认值"集中在一处，
    调用方不用自己 new 两遍 ToolSpec 再 register。

    返回：
        含 get_time 和 calculator 两个工具的 ToolRegistry
    """
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="get_time",
            description="获取当前日期和时间",
            parameters={"type": "object", "properties": {}},
            handler=get_time,  # 传的是函数本身，不是调用结果（没有括号）
        )
    )
    registry.register(
        ToolSpec(
            name="calculator",
            description="计算四则运算表达式",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "如 (1+2)*3"}
                },
                "required": ["expression"],
            },
            handler=calculate,
        )
    )
    return registry
