"""开箱即跑的演示：不需要 API Key。"""

from __future__ import annotations

from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import model_from_env
from agentlab.kernel.tool import Toolbox, register_builtin_tools


def build_loop() -> AgentLoop:
    """组装三样东西：模型 + 工具箱 + 循环。这就是整个 Agent。"""
    tools = register_builtin_tools(Toolbox())
    return AgentLoop(model=model_from_env(), tools=tools)


def ask(question: str, verbose: bool = True) -> str:
    loop = build_loop()
    if verbose:
        print(f"模型: {type(loop.model).__name__} | 工具: {loop.tools.names()}")
    answer = loop.run(question, on_event=print if verbose else None)
    if verbose:
        print(f"\n最终回答: {answer}")
    return answer


def run_demo() -> None:
    print("=" * 60)
    print("py-agent-lab · 最小 Agent Loop 演示（Mock 模式）")
    print("=" * 60)
    ask("现在几点？顺便算 365 * 24 * 3600")
    print("\n" + "-" * 60)
    ask("你好，介绍一下你自己")


if __name__ == "__main__":
    run_demo()
