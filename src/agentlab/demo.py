"""第 04 章演示：严格 schema + 校验自愈的工具层，驱动完整 Agent Loop。不需要 API Key。"""

from __future__ import annotations

from typing import Any

from agentlab.kernel.context import (
    ContextWindow,
    analyze_context,
    audit_prefix,
    split_prefix_suffix,
)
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
    context: ContextWindow | None = None,
) -> str:
    """跑一轮完整对话，把 Loop 的每一次转动打印出来。

    参数：
        model:    模型实现（Mock 或真模型）
        question: 用户问题，作为唯一动态部分放历史最后
        verbose:  是否打印每轮事件
        prompt:   提示词层；默认给一个，传 None 可对照"无 system"的行为
        tools:    工具注册表；默认用第 02 章的两个工具，可换成 ch04 的新工具集
        context:  上下文窗口；None 表示不裁剪（前四章行为），配了则每轮派生视图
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
        elif event == "context_prepared":
            print(
                f"       → 上下文视图：清除 {payload['cleared']} 条旧结果，"
                f"压缩 {payload['compacted']} 条，"
                f"token {payload['original_tokens']} → {payload['view_tokens']}"
            )

    # 把提示词层、工具层、上下文层注入 Loop：
    # system + 示例在 run() 里排到历史最前面；context 每轮发模型前派生裁剪视图。
    loop = AgentLoop(
        model=model, tools=tools, on_event=log, prompt=prompt, context=context
    )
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


def show_context_engineering() -> None:
    """展示第 05 章的上下文工程：构成统计 + Clearing + 缓存切分 + 前缀审计。

    不调用模型，直接演示上下文层的四个关键能力，让"有限资源"看得见：
        1. 一次请求的上下文被拆成五类，各自 token 占比
        2. Tool Clearing 把旧工具结果换成占位，原文还在 history 里（可重算）
        3. 稳定前缀 / 可变后缀的切分点（缓存断点）
        4. prefix_mismatch 审计能抓到"改写早期历史"
    """
    from agentlab.kernel.protocol import Message, ToolCall

    print("\n" + "=" * 60)
    print("上下文工程：有限资源与四把手术刀（第 05 章）")
    print("=" * 60)

    # 造一段"膨胀"的历史：3 轮工具往返，每轮结果都很长。
    history = [
        Message("system", "你是一个助手，回答要简洁。"),
    ]
    for i in range(3):
        history.append(Message("user", f"第 {i + 1} 个问题"))
        history.append(
            Message("assistant", "", tool_calls=[ToolCall(f"c{i}", "get_time", {})])
        )
        history.append(Message("tool", f"工具结果 {i + 1}：" + "数据" * 100, tool_call_id=f"c{i}"))

    # 1) 五类构成统计
    breakdown = analyze_context(history, [{"type": "function", "name": "get_time"}])
    print("\n[1] 上下文构成（估算 token）：")
    for name, value in breakdown.ratios().items():
        print(f"    {name:<9} {value:>6.1%}")
    print(f"    合计 {breakdown.total} tokens —— 注意 history 往往是大头")

    # 2) Tool Clearing
    window = ContextWindow(keep_recent=1)
    view = window.prepare(history)
    print(f"\n[2] Tool Clearing：清掉 {view.cleared} 条旧结果，"
          f"token {view.original_tokens} → {view.view_tokens}，"
          f"省 {view.saved_tokens}")
    print(f"    原 history 仍是 {len(history)} 条（单向生长，没被改）")

    # 3) 缓存前缀切分
    prefix, suffix = split_prefix_suffix(history, prefix_len=1)
    print(f"\n[3] 缓存切分：稳定前缀 {len(prefix)} 条（system）+ "
          f"可变后缀 {len(suffix)} 条；断点之后每轮都变")

    # 4) 前缀审计
    print(f"\n[4] prefix 审计：干净响应 → {audit_prefix([{'type': 'normal'}])}；"
          f"改写前缀 → {audit_prefix([{'type': 'prefix_mismatch'}])}")


def run_demo() -> None:
    """内置演示：Loop 推理 + 工具工程 + 上下文工程展示。"""
    model = model_from_env()
    print("=" * 60)
    print("py-agent-lab · 第 05 章 上下文 + 工具层 + 提示词层 + 最小 Agent Loop（Mock）")
    print("=" * 60)
    chat(model, "现在几点？", context=ContextWindow(keep_recent=1))
    print("\n" + "-" * 60)
    chat(model, "计算 (1+2)*3")
    show_tool_engineering()
    show_file_tool()
    show_context_engineering()


if __name__ == "__main__":
    run_demo()
