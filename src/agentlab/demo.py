"""第 01 章演示：一次 LLM 调用长什么样。不需要 API Key。"""

from __future__ import annotations

from agentlab.kernel.model import ChatModel, model_from_env
from agentlab.kernel.protocol import Message


def chat(model: ChatModel, question: str, verbose: bool = True) -> str:
    """构造 messages -> 调用模型 -> 打印完整的请求与响应协议。"""
    messages = [Message("user", question)]
    if verbose:
        print(f"模型: {type(model).__name__}")
        print("请求 messages:")
        for message in messages:
            print(f"  {message}")

    response = model.chat(messages)
    if verbose:
        print("响应 ChatResponse:")
        print(f"  {response}")
    return response.message.content


def run_demo() -> None:
    model = model_from_env()
    print("=" * 60)
    print("py-agent-lab · 第 01 章 对接 LLM（Mock 模式）")
    print("=" * 60)
    chat(model, "你好，介绍一下你自己")
    print("\n" + "-" * 60)
    chat(model, "现在几点？")


if __name__ == "__main__":
    run_demo()
