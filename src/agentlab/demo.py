"""第 03 章演示：带提示词层的完整 Agent Loop（推理 ↔ 工具 ↔ 观察）。不需要 API Key。"""

from __future__ import annotations

from typing import Any

from agentlab.kernel.loop import AgentLoop, build_default_registry
from agentlab.kernel.model import ChatModel, model_from_env
from agentlab.kernel.prompt import PromptLayer, default_prompt


def chat(
    model: ChatModel,
    question: str,
    verbose: bool = True,
    prompt: PromptLayer | None = None,
) -> str:
    """跑一轮完整对话，把 Loop 的每一次转动打印出来。

    参数：
        model:    模型实现（Mock 或真模型）
        question: 用户问题，作为唯一动态部分放历史最后
        verbose:  是否打印每轮事件
        prompt:   提示词层；默认给一个，传 None 可对照"无 system"的行为
    返回：
        最终回答字符串
    """
    prompt = prompt if prompt is not None else default_prompt()

    def log(event: str, payload: dict[str, Any]) -> None:
        """事件回调：把 Loop 的四种事件转成可读日志（EventHook 签名）。"""
        if not verbose:
            return
        if event == "model_response":
            print(
                f"  [{payload['step']}] → 模型：finish_reason={payload['finish_reason']}，"
                f"tool_calls={payload['tool_calls']}"
            )
        elif event == "tool_result":
            print(f"       → 工具 {payload['name']}：观察 = {payload['observation']}")
        elif event == "max_steps":
            print(f"       → 触发保险丝：{payload['steps']} 步上限")

    # 把提示词层注入 Loop：system + 示例会在 run() 里排到历史最前面。
    loop = AgentLoop(
        model=model, tools=build_default_registry(), on_event=log, prompt=prompt
    )
    if verbose:
        print(f"模型: {type(model).__name__}")
        print(f"问题: {question}")
        print(f"提示词层: system {len(prompt.system)} 字 + {len(prompt.examples)} 条示例")
    answer = loop.run(question)
    if verbose:
        print(f"  ← 最终回答：{answer}")
    return answer


def run_demo() -> None:
    """内置演示：跑两道典型题，展示工具往返在提示词约束下照样闭环。"""
    model = model_from_env()
    print("=" * 60)
    print("py-agent-lab · 第 03 章 提示词层 + 最小 Agent Loop（Mock 模式）")
    print("=" * 60)
    chat(model, "现在几点？")
    print("\n" + "-" * 60)
    chat(model, "计算 (1+2)*3")


if __name__ == "__main__":
    run_demo()
