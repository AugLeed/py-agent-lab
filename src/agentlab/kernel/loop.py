"""第 02 章 · 最小 Agent Loop —— Agent 的心跳。

模型说 → 执行工具 → 观察回填 → 再问模型，循环到模型自己停下来。

三个不变量（后面每一章都在这颗心跳上包能力，不会推翻它们）：

1. **历史单向生长**：每轮只 append，不改写已有消息（改写会破坏缓存与推理保留）。
2. **终止由模型决定**：模型不再发起 tool_calls 才算收敛；max_steps 只是防失控的保险丝。
3. **工具结果是观察**：role="tool" 的独立消息，不是普通文本；对你是日志，对模型是下一轮
   唯一的外部新信息。

Java 类比：这里的 AgentLoop 像一个模板方法——run() 固定了流程骨架，
model 与 tools 通过构造参数注入（策略模式），on_event 是观察者回调。

第 04 章变化：工具层（ToolSpec / ToolRegistry / 工具函数）已独立到 tool.py，
本文件只保留 Loop 骨架。为兼容第 02/03 章的 import，下面 re-export 了那些名字。

第 05 章变化：新增可选 context 字段。每轮发模型前用它派生裁剪视图（清旧工具
结果 / 可选压缩），但 history 本体仍只 append——三个不变量一个都没破。

第 06 章变化：context 字段的类型从具体类放宽成 ContextProvider 协议。
第 05 章的无状态 ContextWindow 与第 06 章的有状态 MemorySession 都能直接注入，
Loop 骨架一行没改——这就是"面向接口编程"的收益。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentlab.kernel.context import ContextProvider
from agentlab.kernel.model import ChatModel
from agentlab.kernel.prompt import PromptLayer
from agentlab.kernel.protocol import Message

# 第 04 章：工具层独立成 tool.py。这里重新导出，保持旧代码
# `from agentlab.kernel.loop import ToolRegistry, build_default_registry` 不破。
# __all__ 明确声明这些是"对外可见的再导出"，ruff 不会报 F401 unused import。
from agentlab.kernel.tool import (  # noqa: F401
    ToolFn,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
    calculate,
    get_time,
)

# EventHook 属于 Loop 的事件机制，留在本模块定义（不属于工具层）。
# 收事件名和载荷字典，什么都不返回（None ≈ Java 的 void）。
EventHook = Callable[[str, dict[str, Any]], None]

__all__ = [
    "AgentLoop",
    "EventHook",
    "ToolFn",
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
    "calculate",
    "get_time",
]


@dataclass
class AgentLoop:
    """最小智能体循环：把模型、工具、事件拼成一台"心跳机"。

    Java 类比：模板方法模式 —— run() 是固定的算法骨架，
    model 和 tools 通过构造器注入（策略），on_event 是观察者（Observer）回调。

    字段：
        model:     大脑，任何实现 ChatModel 的对象（Mock 或真的）
        tools:     可用的工具注册表（第 04 章起由 tool.py 提供，含校验与错误自愈）
        max_steps: 步数上限，只是防失控的保险丝，不是正常终止条件
        on_event:  事件回调；None 表示没人订阅，_emit 会变成空操作
        prompt:    第 03 章加的行为边界层；None 表示不注入 system/示例，
                   历史从裸 user 消息开始（保持第 02 章的行为）
        context:   第 05 章加的上下文提供者；None 表示发给模型的就是原 history
                   （保持前四章行为）。配了以后每轮发模型前先 prepare() 出裁剪视图，
                   但 history 本身仍只 append、单向生长。第 06 章起类型是协议，
                   ContextWindow（无状态视图）与 MemorySession（有状态记忆）都能传。
    """

    model: ChatModel
    tools: ToolRegistry
    max_steps: int = 8
    on_event: EventHook | None = None
    prompt: PromptLayer | None = None
    context: ContextProvider | None = None

    def _emit(self, event: str, **payload: Any) -> None:
        """发一个事件给订阅者（如果有）。

        参数：
            event:    事件名，如 "model_response" / "tool_result"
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

        第 04 章不改这个骨架：工具层的严格 schema 与校验都藏在
        self.tools.schemas() / self.tools.dispatch() 内部，Loop 无感知。
        """
        # 起点：配了提示词层就从 [system, ...examples, user] 开始（第 03 章），
        # 没配就退回裸 [user]（第 02 章行为）。后面只会 append，绝不回头改写——
        # system 与示例一旦入史就固定，正是"静态放前、动态放后"的落点。
        history: list[Message] = (
            self.prompt.build_messages(goal)
            if self.prompt is not None
            else [Message("user", goal)]
        )

        # 第 05 章：system + 示例是"静态前缀"，算出来给 ContextWindow 保护，
        # 压缩时不许动它们（教案 5.5 的精确前缀纪律）。没配 prompt 时是 0。
        protected_prefix = (
            len(self.prompt.build_messages("")) - 1 if self.prompt is not None else 0
        )

        # range(1, max_steps+1) 生成 1..max_steps
        # Java 等价：for (int step = 1; step <= max_steps; step++)
        for step in range(1, self.max_steps + 1):
            # 1) 推理：把历史和工具清单一起交给模型。
            #    第 05 章变化：配了 context 就先派生一份裁剪视图再发——
            #    清掉旧工具结果 / 必要时压缩，但 history 本体一个字不改。
            #    没配 context 时 visible 就是 history 本身，前四章行为原样保留。
            visible = history  # 默认：没配 context 时发的就是原 history（向后兼容）
            if self.context is not None:
                view = self.context.prepare(history, protected_prefix=protected_prefix)
                visible = view.messages
                self._emit(
                    "context_prepared",
                    step=step,
                    cleared=view.cleared,
                    compacted=view.compacted,
                    original_tokens=view.original_tokens,
                    view_tokens=view.view_tokens,
                )
            # schemas() 返回 strict schema（additionalProperties:false，第 04 章）。
            response = self.model.chat(visible, self.tools.schemas())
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
            #    dispatch() 现在会在执行前校验参数，失败返回结构化 ok=false 观察，
            #    模型读到后能自愈——Loop 这一层完全不用改。
            for call in response.message.tool_calls:
                observation = self.tools.dispatch(call)
                history.append(
                    # tool_call_id 把"这条观察"和"那次调用"配对（第 01 章讲过的字段）。
                    Message(role="tool", content=observation, tool_call_id=call.id)
                )
                self._emit(
                    "tool_result", step=step, name=call.name, observation=observation
                )
            # 5) 下一轮循环：带着变长的 history 再次问模型，观察成为它唯一的外部新信息。

        # 保险丝：只有模型失控、一直请求工具才会走到这里，正常收敛不会触发。
        self._emit("max_steps", steps=self.max_steps)
        return f"达到最大步数（{self.max_steps}），任务未完成"
