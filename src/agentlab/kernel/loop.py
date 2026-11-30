"""第 02 章 · 最小 Agent Loop。

Agent 的本质一句话：模型在循环里根据环境反馈调用工具。

五阶段：
    组装上下文 → 调模型 → 解析工具调用 → 执行工具并回填 → 判断是否终止

三个不变量：
    1. 历史单向生长（只 append）
    2. 终止由模型决定（不再发起 tool_calls），MAX_STEPS 只是保险丝
    3. 工具结果对你是日志，对模型是 Observation
"""

from __future__ import annotations

from collections.abc import Callable

from agentlab.kernel.model import ChatModel
from agentlab.kernel.prompt import SYSTEM_PROMPT
from agentlab.kernel.protocol import Message
from agentlab.kernel.tool import Toolbox

EventSink = Callable[[str], None]


class AgentLoop:
    """最小可运行的内核：没有框架、没有黑盒。"""

    def __init__(
        self,
        model: ChatModel,
        tools: Toolbox,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 8,
    ) -> None:
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.history: list[Message] = []

    def run(self, user_input: str, on_event: EventSink | None = None) -> str:
        """跑一次完整对话，返回给用户的最终回答。"""

        def emit(text: str) -> None:
            if on_event:
                on_event(text)

        self.history = [Message("system", self.system_prompt), Message("user", user_input)]

        for step in range(1, self.max_steps + 1):
            emit(f"[{step}] → 调用模型，当前上下文 {len(self.history)} 条消息")
            response = self.model.chat(self.history, self.tools.schemas())

            # 不变量 1：模型的回答直接 append，不改写历史。
            self.history.append(response.message)

            if not response.message.tool_calls:
                emit(f"[{step}] ← 模型给出最终回答")
                return response.message.content

            emit(f"[{step}] ← 模型发起 {len(response.message.tool_calls)} 个工具调用")
            for call in response.message.tool_calls:
                emit(f"      工具 {call.name}({call.arguments})")
                # 不变量 3：工具结果是独立消息，作为下一轮 Observation。
                result = self.tools.execute(call)
                self.history.append(Message("tool", result, tool_call_id=call.id))
                emit(f"      观察 → {result[:80]}")

        return f"已达到最大步数 {self.max_steps}，停止执行。"
