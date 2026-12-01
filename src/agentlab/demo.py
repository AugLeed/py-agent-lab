"""第 02 章演示：一次完整的 Agent Loop（推理 ↔ 工具 ↔ 观察）。不需要 API Key。"""

from __future__ import annotations

from typing import Any

from agentlab.kernel.loop import AgentLoop, build_default_registry
from agentlab.kernel.model import ChatModel, model_from_env


def chat(model: ChatModel, question: str, verbose: bool = True) -> str:
    """跑一轮完整对话，把 Loop 的每一次转动打印出来。"""

    def log(event: str, payload: dict[str, Any]) -> None:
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

    loop = AgentLoop(model=model, tools=build_default_registry(), on_event=log)
    if verbose:
        print(f"模型: {type(model).__name__}")
        print(f"问题: {question}")
    answer = loop.run(question)
    if verbose:
        print(f"  ← 最终回答：{answer}")
    return answer


def run_demo() -> None:
    model = model_from_env()
    print("=" * 60)
    print("py-agent-lab · 第 02 章 最小 Agent Loop（Mock 模式）")
    print("=" * 60)
    chat(model, "现在几点？")
    print("\n" + "-" * 60)
    chat(model, "计算 (1+2)*3")


if __name__ == "__main__":
    run_demo()
