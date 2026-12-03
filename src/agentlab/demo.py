"""第 04 章演示：严格 schema + 校验自愈的工具层，驱动完整 Agent Loop。不需要 API Key。"""

from __future__ import annotations

from typing import Any

from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import ChatModel, model_from_env
from agentlab.kernel.prompt import PromptLayer, default_prompt
from agentlab.kernel.protocol import ToolCall
from agentlab.kernel.tool import (
    ToolRegistry,
    build_default_registry,
    build_file_registry,
    build_support_registry,
)


def chat(
    model: ChatModel,
    question: str,
    verbose: bool = True,
    prompt: PromptLayer | None = None,
    tools: ToolRegistry | None = None,
) -> str:
    """跑一轮完整对话，把 Loop 的每一次转动打印出来。

    参数：
        model:    模型实现（Mock 或真模型）
        question: 用户问题，作为唯一动态部分放历史最后
        verbose:  是否打印每轮事件
        prompt:   提示词层；默认给一个，传 None 可对照"无 system"的行为
        tools:    工具注册表；默认用第 02 章的两个工具，可换成 ch04 的新工具集
    返回：
        最终回答字符串
    """
    prompt = prompt if prompt is not None else default_prompt()
    tools = tools if tools is not None else build_default_registry()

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

    # 把提示词层与工具层注入 Loop：system + 示例会在 run() 里排到历史最前面。
    loop = AgentLoop(model=model, tools=tools, on_event=log, prompt=prompt)
    if verbose:
        print(f"模型: {type(model).__name__}")
        print(f"问题: {question}")
        print(f"提示词层: system {len(prompt.system)} 字 + {len(prompt.examples)} 条示例")
    answer = loop.run(question)
    if verbose:
        print(f"  ← 最终回答：{answer}")
    return answer


def show_tool_engineering() -> None:
    """展示第 04 章的工具工程：严格 schema + 参数校验 + 结构化错误。

    不调用模型，直接演示工具层的三个关键能力，让"严格"和"自愈"看得见：
        1. strict schema 长什么样（additionalProperties / enum / default）
        2. 缺字段、幻觉字段、类型错、枚举错分别怎么被拦下
        3. 错误观察是可操作的 JSON，模型读到就知道怎么改
    """
    print("\n" + "=" * 60)
    print("工具工程：严格 schema 与错误自愈（第 04 章）")
    print("=" * 60)

    support = build_support_registry()
    schema = support.schemas()[1]  # support_refund：带 enum 的那个
    print("\n[1] 退款工具的严格 schema：")
    print(f"    name = {schema['function']['name']}")
    print(f"    strict = {schema['function']['strict']}")
    print(f"    parameters = {schema['function']['parameters']}")

    print("\n[2] 参数校验：四种坏参数都在边界被拦下")
    cases = [
        ("缺字段", ToolCall("c1", "support_refund", {"order_id": "O123"})),
        (
            "幻觉字段",
            ToolCall(
                "c2", "support_refund", {"order_id": "O123", "refund_reason": "damaged", "x": 1}
            ),
        ),
        (
            "类型错",
            ToolCall("c3", "support_refund", {"order_id": 123, "refund_reason": "damaged"}),
        ),
        (
            "枚举错",
            ToolCall("c4", "support_refund", {"order_id": "O123", "refund_reason": "because"}),
        ),
    ]
    for label, call in cases:
        print(f"    {label} → {support.dispatch(call)}")

    print("\n[3] 未知工具：列出可用名字，让模型一次改对")
    print(f"    {support.dispatch(ToolCall('c5', 'refund', {}))}")


def show_file_tool() -> None:
    """展示第 04 章的边界处理：文件读取的截断与错误自愈。"""
    print("\n" + "=" * 60)
    print("边界处理：文件工具（第 04 章）")
    print("=" * 60)
    files = build_file_registry()
    print(
        "\n[1] 不存在的文件 → "
        f"{files.dispatch(ToolCall('f1', 'file_read', {'path': '/no/such/file'}))}"
    )
    print(
        "[2] 设 5 字符上限 → "
        f"{files.dispatch(ToolCall('f2', 'file_read', {'path': 'README.md', 'max_chars': 5}))}"
    )
    print(
        f"[3] think 暂停键 → {files.dispatch(ToolCall('f3', 'think', {'note': '先查再算'}))}"
    )
    print(f"\n已注册工具（命名空间）：{files.names()}")


def run_demo() -> None:
    """内置演示：Loop 推理 + 工具工程展示。"""
    model = model_from_env()
    print("=" * 60)
    print("py-agent-lab · 第 04 章 工具层 + 提示词层 + 最小 Agent Loop（Mock 模式）")
    print("=" * 60)
    chat(model, "现在几点？")
    print("\n" + "-" * 60)
    chat(model, "计算 (1+2)*3")
    show_tool_engineering()
    show_file_tool()


if __name__ == "__main__":
    run_demo()
