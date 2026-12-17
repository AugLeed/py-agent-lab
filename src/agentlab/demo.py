"""第 13 章演示：前沿收束 + 性能部署 + 评测 + 确定性约束 + 子代理 + Harness + Skills + MCP + Loop。

全部用 Mock 模式即可运行，不需要 API Key。
演示用到的真实文件统一放在项目根的 doc/ 目录（见 doc/README.md），
不再用 tempfile.TemporaryDirectory()——跑完就能打开看、改了再跑。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from agentlab.kernel.context import (
    ContextWindow,
    analyze_context,
    audit_prefix,
    split_prefix_suffix,
)
from agentlab.kernel.evaluation import (
    AssertionJudge,
    EvalCase,
    EvalRunner,
    InfraConfig,
    RunOutcome,
    Variant,
    compare_infra,
    read_table,
)
from agentlab.kernel.frontier import (
    CONSENSUS,
    METHODOLOGY_ONE_LINER,
    audit_project,
    consensus_table,
    final_summary,
    methodology_breakdown,
    roadmap_table,
)
from agentlab.kernel.guardrails import (
    AgentSettings,
    Brakes,
    CheckResult,
    Hook,
    HookRegistry,
    HookResult,
    PermissionPolicy,
    Sandbox,
    StopGate,
    UnattendedPlan,
    build_default_guardrails,
    build_guarded_loop,
    classify_risk,
    rule_placement,
)
from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.mcp import (
    InProcessMcpTransport,
    McpClient,
    McpHost,
    StdioMcpTransport,
    build_code_api_index,
    build_notes_server,
    build_weather_server,
    jsonrpc_request,
    jsonrpc_result,
)
from agentlab.kernel.memory import LlmSummarizer, MemorySession, build_summary_prompt, trim
from agentlab.kernel.memory_tool import (
    build_memory_registry,
    memory_system_prompt,
)
from agentlab.kernel.model import ChatModel, model_from_env
from agentlab.kernel.performance import (
    Meter,
    MeteringModel,
    MisalignmentError,
    ReasoningConfig,
    RetryPolicy,
    SafetyMonitor,
    SlowDownError,
    Task,
    build_default_router,
    build_ptcc_registry,
    cache_boundary,
    deployment_checklist,
    preflight_audit,
    ptcc_decision,
    strip_sampling,
)
from agentlab.kernel.policy import (
    ContextPolicy,
    ContextStats,
    apply_policy,
    clear_with_policy,
)
from agentlab.kernel.prompt import PromptLayer, default_prompt
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall
from agentlab.kernel.skills import SkillRegistry, build_skill_registry
from agentlab.kernel.subagent import (
    HarnessSession,
    RecursionLimitError,
    SubagentRunner,
    SubagentSpec,
    build_delegation_registry,
)
from agentlab.kernel.tool import (
    ToolRegistry,
    build_default_registry,
    build_file_registry,
    build_support_registry,
)

# 项目根目录：demo.py 位于 <root>/src/agentlab/demo.py，往上三级即项目根。
# 用 __file__ 定位而不是 cwd，这样从任意目录启动 make run 都能找到 doc/。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOC_ROOT = PROJECT_ROOT / "doc"


class _SummaryModel(ChatModel):
    """摘要演示专用模型桩：只回一段固定摘要。

    为什么不用 MockChatModel：摘要 prompt 里含"时间线里程碑"等字样，
    Mock 会误判成用户问时间、发起工具调用，导致 content 为空——
    这恰好说明"摘要模型要独立配置、不能复用主 Agent 的关键词规则"。
    """

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        return ChatResponse(Message("assistant", "摘要：根因已定位，下一步写修复计划"))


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
    sample = DOC_ROOT / "ch04" / "sample.txt"
    print(
        "\n[1] 不存在的文件 → "
        f"{files.dispatch(ToolCall('f1', 'file_read', {'path': '/no/such/file'}))}"
    )
    print(
        f"[2] 读 doc/ch04/sample.txt，设 5 字符上限 → "
        f"{files.dispatch(ToolCall('f2', 'file_read', {'path': str(sample), 'max_chars': 5}))}"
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


def show_memory_session() -> None:
    """展示第 06 章会话记忆：裁剪 + 摘要 Prompt + 模型摘要 + 里程碑 + 持久化。

    摘要器默认用规则实现，让"折叠发生了什么"直接可见；模型摘要用 Mock 演示
    适配器，不额外联网花钱。
    """
    print("\n" + "=" * 60)
    print("会话记忆：Trimming 与 Summarization 的组合（第 06 章）")
    print("=" * 60)

    # 造 5 轮对话，每轮 user + assistant，方便按"轮"数。
    turns: list[Message] = []
    for i in range(5):
        turns.append(Message("user", f"问题{i}"))
        turns.append(Message("assistant", f"回答{i}"))

    # 1) 纯 Trimming：按 user 锚点保留最近 2 轮，更早的整轮丢掉。
    trimmed, dropped = trim(turns, max_turns=2)
    print(f"\n[1] Trimming：丢掉 {dropped} 条，保留 {[m.content for m in trimmed]}")

    # 2) 摘要 Prompt：教案 6.3.5 的九原则落成一个可注入的模板。
    prompt = build_summary_prompt(old_summary="旧摘要", fold=turns[:2], use_case="客服")
    print("\n[2] 摘要 Prompt 前 10 行（固定章节 + 矛盾检查 / 时间流 / UNVERIFIED）：")
    for line in prompt.splitlines()[:10]:
        print(f"    {line}")

    # 3) 规则摘要折叠：近期逐字保留，早段折进摘要。
    session = MemorySession(max_recent=4)
    for message in turns:
        session.add(message)
    view = session.context()
    print(f"\n[3] 规则摘要折叠：真实历史 {len(session.history)} 条 → 视图 {len(view)} 条")
    print(f"    摘要首行：{session.summary.splitlines()[0]}")
    print(f"    近期原文：{[m.content for m in view[1:]]}")

    # 4) 模型摘要：把 ChatModel 适配成 MemorySummarizer（教案 6.3.3）。
    llm_session = MemorySession(max_recent=2, summarizer=LlmSummarizer(model=_SummaryModel()))
    for message in turns:
        llm_session.add(message)
    llm_session.context()
    print(f"\n[4] 模型摘要适配器：额外调用 1 次模型 → 摘要 = {llm_session.summary}")

    # 5) 里程碑压缩：阶段结束时把剩余近期消息一次性蒸馏。
    session.add(Message("user", "根因已确认，写修复计划"))
    folded = session.fold_milestone("锁定根因")
    print(f"\n[5] 里程碑压缩：又折了 {folded} 条；摘要末尾 = {session.summary.splitlines()[-1]}")

    # 6) 持久化：落到 doc/ch06/session.json 再读回，进程重启后状态不丢。
    #    文件留在项目里，跑完可以直接打开看它长什么样。
    path = session.save_json(DOC_ROOT / "ch06" / "session.json")
    restored = MemorySession.load_json(path)
    same = restored.summary == session.summary and restored.history == session.history
    count = len(restored.history)
    print(f"\n[6] 持久化：doc/ch06/session.json 恢复后 {count} 条，状态一致 = {same}")

    # 7) 作为 context 注入 Loop：MemorySession 与第 05 章 ContextWindow 可互换。
    events: list[str] = []
    loop = AgentLoop(
        model=model_from_env(),
        tools=build_default_registry(),
        on_event=lambda event, payload: events.append(event),
        context=MemorySession(max_recent=3),
    )
    answer = loop.run("现在几点？")
    print(
        f"\n[7] Loop 接入：context_prepared = {'context_prepared' in events}，"
        f"回答 = {answer[:30]}"
    )


def show_context_policy() -> None:
    """展示第 07 章三原语整合：先 profiling，再按策略组合 Clearing + Compaction。"""
    print("\n" + "=" * 60)
    print("三原语整合：先测量再决策（第 07 章）")
    print("=" * 60)

    # 1) profiling：先找 token 大头是谁（教案 7.7 的决策纪律）。
    stats = ContextStats()
    stats.observe("read_file", "x" * 400)
    stats.observe("search", "y" * 60)
    stats.observe_history([Message("user", "研究任务")])
    print(f"\n[1] Profiling：{stats.report(top_n=2)}")
    print(f"    建议先开：{stats.recommend()}（工具输出占大头就先清）")

    # 2) 策略配置：research / support 两个预设，不搞三件套全开。
    research = ContextPolicy.research()
    print("\n[2] 研究型策略：")
    for key, value in research.as_dict().items():
        print(f"    {key} = {value}")
    print(f"    压缩提示词首行：{research.compact_instructions.splitlines()[0]}")

    # 3) 先单看带白名单的 Clearing：tool_call_id 把结果和调用名配对。
    history = [
        Message(
            "assistant",
            "",
            tool_calls=[
                ToolCall("c1", "memory_view", {}),
                ToolCall("c2", "search", {}),
            ],
        ),
        Message("tool", "不可再生的记忆快照", tool_call_id="c1"),
        Message("tool", "大段搜索结果", tool_call_id="c2"),
        Message("user", "继续研究，重点写结论"),
        Message("assistant", "已确认 A，排除 B，未决 C"),
    ]
    cleared_view, cleared_n, edits = clear_with_policy(
        history, keep_recent=0, exclude_tools=("memory_view",), clear_at_least=0
    )
    print(f"\n[3] 白名单 Clearing：清 {cleared_n} 条；"
          f"记忆快照 = {cleared_view[1].content}，搜索结果 = {cleared_view[2].content[:12]}")
    print(f"    applied_edits：{edits[0]}")

    # 4) 组合编排：Clearing 之后再做 Compaction，并原样透传压缩产物。
    policy = ContextPolicy(
        clear_trigger=0,
        clear_keep=0,
        clear_at_least=0,
        exclude_tools=("memory_view",),  # 记忆快照不可再生，保护
        compact_trigger=0,
        compact_keep_recent=1,
    )
    view, _ = apply_policy(
        history, policy=policy, summarizer=lambda msgs: "发现 A；排除 B；未决 C"
    )
    print(
        f"\n[4] 组合结果：清 {view.cleared} 条 / 压 {view.compacted} 条，"
        f"token {view.original_tokens} → {view.view_tokens}"
    )
    summaries = [m.content for m in view.messages if "【历史摘要】" in m.content]
    print(f"    压缩产物原样透传：{summaries[0] if summaries else '(无)'}")


def show_memory_tools() -> None:
    """展示第 07 章 Memory Tool：六操作 + 路径穿越防护 + 注册进 Loop。"""
    print("\n" + "=" * 60)
    print("自主记忆工具：模型自己读写的结构化笔记（第 07 章）")
    print("=" * 60)

    print(f"\n[1] 系统提示：{memory_system_prompt().splitlines()[0]}")

    memory_root = DOC_ROOT / "ch07" / "memory"
    # create 拒绝覆盖已存在文件；先删掉上次演示留下的笔记，保证反复运行输出一致。
    note = memory_root / "decisions" / "auth.md"
    note.unlink(missing_ok=True)
    registry = build_memory_registry(memory_root)
    print(f"\n[2] 注册工具：{registry.names()}（数据落在 doc/ch07/memory/）")

    created = registry.dispatch(
        ToolCall("c1", "memory_create", {"path": "decisions/auth.md", "content": "选用 JWT"})
    )
    print(f"    create → {created}")

    updated = registry.dispatch(
        ToolCall(
            "c2",
            "memory_str_replace",
            {"path": "decisions/auth.md", "old": "JWT", "new": "Session"},
        )
    )
    print(f"    str_replace → {updated}")

    viewed = registry.dispatch(ToolCall("c3", "memory_view", {"path": "decisions/auth.md"}))
    print(f"    view → {viewed}")

    blocked = registry.dispatch(ToolCall("c4", "memory_view", {"path": "../../etc/passwd"}))
    print(f"\n[3] 路径穿越防护：{blocked}")


def show_mcp() -> None:
    """展示第 08 章 MCP：JSON-RPC 信封 + 三原语 + stdio + Host 桥接。"""
    print("\n" + "=" * 60)
    print("MCP：工具生态的 USB-C（第 08 章）")
    print("=" * 60)

    # 1) 数据层：JSON-RPC 2.0 信封。_meta 自带版本 = 无状态协议。
    envelope = jsonrpc_request("tools/list", {"cursor": "1"}, request_id=7)
    print(f"\n[1] 请求信封：{json.dumps(envelope, ensure_ascii=False)}")
    print(f"    响应信封：{json.dumps(jsonrpc_result(7, {'tools': []}), ensure_ascii=False)}")
    print("    通知（无 id）不回响应；错误用 error 对象而不是 HTTP 状态码")

    # 2) 进程内直连：三原语 + 分页（weather server 故意 page_size=1）。
    client = McpClient("weather", InProcessMcpTransport(build_weather_server()))
    init = client.initialize()
    print(f"\n[2] initialize：{init['serverInfo']} / {init['protocolVersion']}")
    tools = client.list_tools()
    print(f"    tools/list（自动翻完 cursor）：{[t['name'] for t in tools]}")
    print(f"    二次 list 命中缓存：{len(client.list_tools())} 条，无需再拉")
    print(f"    resources/read：{client.read_resource('resource://weather/cities')[0]['text']}")
    print(f"    prompts/get：{[m['role'] for m in client.get_prompt('weather_report')]}")

    # 3) 真实传输：启动子进程，走 stdin/stdout 逐行 JSON。
    stdio_transport = StdioMcpTransport([sys.executable, "-m", "agentlab.kernel.mcp"])
    stdio_client = McpClient("weather", stdio_transport)
    try:
        text = stdio_client.call_tool("get_weather", {"city": "深圳"})["content"][0]["text"]
        print(f"\n[3] 真实 stdio 往返：工具调用结果 = {text}")
    finally:
        stdio_client.close()

    # 4) Host 聚合两个 server：同名 search 靠命名空间共存，再接进 Loop。
    host = McpHost()
    host.connect("weather", InProcessMcpTransport(build_weather_server()))
    host.connect("notes", InProcessMcpTransport(build_notes_server()))
    registry = host.tool_registry()
    print(f"\n[4] Host 聚合注册表：{registry.names()}")
    result = registry.dispatch(ToolCall("c1", "mcp_notes_search", {"keyword": "登录"}))
    print(f"    分派 mcp_notes_search：{result}")

    # 5) 代码执行模式：工具定义物化成虚拟文件树，按需加载而非全塞上下文。
    index = build_code_api_index(host)
    first_path = next(iter(index))
    print(f"\n[5] 代码 API 索引：{list(index)}")
    print(f"    {first_path} 的函数桩：{index[first_path].splitlines()[0]}")


def show_skills() -> None:
    """展示第 09 章 Skills：元数据目录 → 正文 → 捆绑文件/脚本的三层披露。"""
    print("\n" + "=" * 60)
    print("Skills：给 Agent 的新员工入职指南（第 09 章）")
    print("=" * 60)

    # 技能包是预置在 doc/ 里的真实文件，跑完可以直接打开改（见 doc/README.md）。
    registry = SkillRegistry.discover(DOC_ROOT / "ch09" / "skills")

    # ① 元数据：启动时常驻系统提示词，只有 name + description。
    print("\n[1] 第 ① 层 · 元数据目录（常驻 system prompt）：")
    for line in registry.catalog_prompt().splitlines()[3:5]:
        print(f"    {line}")
    status = registry.status()
    # 分母是「全量加载」= 目录 + 全部正文（161），不是正文本身（84）。
    # 把三个数都打印出来，读者才能拿 1 - 77/161 验算那个百分比。
    print(
        f"    成本：目录常驻 {status['catalog_tokens']} token vs 全量加载 "
        f"{status['full_load_tokens']} token（目录 {status['catalog_tokens']} + "
        f"正文 {status['all_body_tokens']}），省 {status['saving_ratio']:.0%}"
    )

    # ② 正文：模型判断相关才加载。
    body = registry.load("pdf")
    body_lines = [line for line in body.splitlines() if line.strip()]
    print(f"\n[2] 第 ② 层 · skill_load 正文首条指令：{body_lines[2]}")

    # ③ 捆绑文件：只给索引，正文按需读。
    files = json.loads(registry.list_files("pdf"))["files"]
    print(f"\n[3] 第 ③ 层 · 文件索引：{files}")
    forms = json.loads(registry.read_file("pdf", "forms.md"))
    first_line = next(line for line in forms["content"].splitlines() if line.strip())
    print(f"    按需读 forms.md：{first_line}")

    # ③ 捆绑脚本：不读代码，只给参数，拿确定性结构化结果。
    scripted = json.loads(registry.run_script("pdf", "extract_fields.py", ["amount"]))
    print(f"\n[4] 确定性脚本：exit={scripted['exit_code']}，stdout={scripted['stdout']}")

    # 安全边界：模型给的路径不可信，越界直接返回结构化错误。
    blocked = json.loads(registry.read_file("pdf", "../../etc/passwd"))
    print(f"\n[5] 路径穿越防护：{blocked}")

    # 三层能力做成第 04 章工具，模型自己决定何时展开哪一层。
    tools = build_skill_registry(registry)
    print(f"\n[6] 注册进 Loop 的工具：{tools.names()}")


def show_subagents() -> None:
    """展示第 10 章子代理：隔离、摘要、并发、委派、递归防护、Harness。"""
    print("\n" + "=" * 60)
    print("子代理与多智能体：架构层的上下文隔离（第 10 章）")
    print("=" * 60)

    # 子代理用固定 Mock，避免委派真模型产生额外 token 账单（教案 10.0 的 ×15 提醒）。
    from agentlab.kernel.model import MockChatModel

    mock = MockChatModel()
    spec = SubagentSpec(
        name="researcher",
        system="你是研究员：只回结论，不要回原始抓取内容。可用工具：时间、计算器。",
        tools=build_default_registry(),
        max_steps=4,
    )
    runner = SubagentRunner(model=mock, max_concurrent=2, max_depth=2)

    # 1) spawn：全新窗口，只有 [system, user]，子代理的工具往返不进主窗口。
    spawned = runner.spawn(spec, "研究一下 MCP 协议")
    print(f"\n[1] spawn 独立窗口：摘要 = {spawned.summary[:32]}")
    print(f"    只回摘要 {spawned.tokens} 字符（steps={spawned.steps}），完整历史留在子窗口")

    # 2) fork：继承父窗口快照（system + 快照 + 新任务），父子历史分叉不共享。
    parent = [Message("user", "前情：我们在做上下文工程"),
              Message("assistant", "已确认三原语")]
    forked = runner.fork(spec, "接着分析子代理", inherited=parent)
    print(f"\n[2] fork 继承快照：{len(parent)} 条父消息进静态前缀；摘要 = {forked.summary[:28]}")
    print(f"    父列表仍是 {len(parent)} 条（快照复制，没被子窗口改写）")

    # 3) 并发派发：结果按输入顺序返回，并发度受 max_concurrent 约束。
    jobs = [(spec, f"现在几点？任务{i}") for i in range(3)]
    results = runner.run_many(jobs)
    print(f"\n[3] run_many 并发：{len(results)} 个任务，max_concurrent=2，"
          f"顺序稳定 = {[r.summary[:8] for r in results]}")

    # 4) 委派工具：把子代理注册成主 Agent 可调用的工具，由模型决定派给谁。
    registry = build_delegation_registry(runner, [spec])
    raw = registry.dispatch(ToolCall("d1", "delegate_researcher", {"task": "研究 Skills"}))
    print(f"\n[4] 委派工具：{registry.names()} → {raw[:90]}")

    # 5) 递归防护：深度到顶就拒绝，防"子代理再生子代理"无限套娃。
    try:
        runner.spawn(spec, "再派一层", depth=2)
    except RecursionLimitError as exc:
        print(f"\n[5] 递归防护：depth=2 被拒 → {exc.code}（{exc.message}）")

    # 6) Harness：跨窗口续作。先重置 doc/ch10 的可写文件保证幂等。
    _reset_harness_files()
    harness = HarnessSession.open(DOC_ROOT / "ch10")
    state = harness.onboard()
    print("\n[6] Harness 上手：新会话固定四步")
    print(f"    工作目录 = {Path(state['cwd']).name}/；进度 {len(state['recent_progress'])} 行；"
          f"待办 {state['pending']} 项")
    print(f"    下一个功能 = {state['next_feature']['id']} {state['next_feature']['description']}")
    print(f"    init.sh 存在 = {state['init_script'] is not None}")

    # 7) 过早宣布胜利被拒；一次只完成一个功能，进度与清单落盘。
    verdict = harness.finish()
    print(f"\n[7] 收尾检查：{verdict['error']} → 剩余 {verdict['pending']}")
    print(f"    完成 F3 → {harness.complete_feature('F3', '委派链路已用测试钉住')}")
    print(f"    完成 F4 → {harness.complete_feature('F4', '跨窗口续作已演练')}")
    print(f"    再收尾 → {harness.finish()}；进度末行 = {harness.progress.tail()[-1]}")
    print("    文件留在 doc/ch10/：feature_list.json + progress.txt，下个窗口直接读")


class StopDemoModel(ChatModel):
    """Stop 检查演示专用模型：第一次想直接收尾，看到观察后才承认要继续修。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        self.calls += 1
        if messages[-1].role == "tool":
            return ChatResponse(Message("assistant", "已补上测试，现在可以收尾"))
        return ChatResponse(Message("assistant", "我先宣布完成"))


def show_guardrails() -> None:
    """展示第 11 章确定性约束：把"必须/绝不"从模型提示词搬进框架强制层。

    七块能力一遍跑完：黄金法则分层 → 权限 deny → Hooks → Sandbox →
    Stop 检查（真实 Loop 端到端）→ 七类护栏 → 无人值守五问 + settings.json 落盘。
    全程 Mock，不联网；写文件只落在 doc/ch11/ 且幂等。
    """
    print("\n" + "=" * 60)
    print("工程与确定性约束：把『必须/绝不』搬出模型大脑（第 11 章）")
    print("=" * 60)

    # 1) 黄金法则：允许例外 → prompt；零例外 → framework。
    print("\n[1] 黄金法则（教案 11.2）：")
    for rule, exceptions in (("代码风格偏好", True), ("提交前扫描密钥", False)):
        print(f"    {rule} → {rule_placement(exceptions)} 层")

    # 2) 权限：deny 在 bypassPermissions 下也生效——这是 .env 禁令的落点。
    policy = PermissionPolicy.from_lists(
        allow=("Read", "Bash(./mvnw test)"),
        ask=("Bash(git push *)",),
        deny=("Read(./.env)", "Read(./secrets/**)"),
        mode="bypassPermissions",
    )
    env_decision = policy.check("Read", {"path": "./.env"})
    readme_decision = policy.check("Read", {"path": "./README.md"})
    print(f"\n[2] 权限（bypassPermissions 模式）：读 .env → {env_decision}"
          f"；读 README.md → {readme_decision}")

    # 3) Hooks：PreToolUse 阻断禁区，PostToolUse 改写交给模型的观察，全程留审计。
    hooks = HookRegistry()

    def forbid_migrations(tool: str, args: dict[str, Any]) -> HookResult:
        """确定性规则：migrations/ 下的文件谁都不许改（零例外）。"""
        path = str(args.get("file_path", args.get("path", "")))
        if path.startswith("migrations/"):
            return HookResult.block(f"禁止触碰 migrations/：{path}")
        return HookResult.ok()

    def auto_format(tool: str, args: dict[str, Any]) -> HookResult:
        """PostToolUse：模拟自动格式化，用 data 改写观察。"""
        payload = json.loads(str(args["observation"]))
        payload["formatted"] = True
        return HookResult.ok(observation=json.dumps(payload, ensure_ascii=False))

    hooks.register(Hook("pre_tool_use", "Edit|Write|Read", forbid_migrations,
                        description="forbid-migrations"))
    hooks.register(Hook("post_tool_use", "Edit|Write", auto_format, description="auto-format"))
    blocked = hooks.run("pre_tool_use", "Write", {"file_path": "migrations/001.sql"})
    rewritten = hooks.run("post_tool_use", "Write", {"observation": '{"ok": true}'})
    print(f"\n[3] PreToolUse 阻断：{blocked.reason}")
    print(f"    PostToolUse 改写观察：{rewritten.data['observation']}")
    print(f"    审计留痕 {len(hooks.audit_log())} 条（约束必须可审计）")

    # 4) Sandbox：deny 只拦"识别到的读取"，沙箱拦"真的打开的路径 + 网络"。
    sandbox = Sandbox(workspace=DOC_ROOT)
    print("\n[4] Sandbox 边界：")
    print(f"    读 .env → {sandbox.check('Read', {'path': '.env'}).reason}")
    escape_reason = sandbox.check("Read", {"path": "../../etc/passwd"}).reason
    print(f"    越界 ../../etc/passwd → {escape_reason}")
    print(f"    默认禁网 web_fetch → {sandbox.check('web_fetch', {'url': 'https://x'}).reason}")

    # 5) Stop 检查：真实 AgentLoop 端到端，exit 2 阻断 → stderr 回填 → 模型继续。
    events: list[tuple[str, dict[str, Any]]] = []

    def must_pass_tests(messages: list[Message]) -> CheckResult:
        """能运行的检查：模型没收到"stop_check_blocked"观察就认为测试没跑。"""
        if any("stop_check_blocked" in m.content for m in messages):
            return CheckResult.passed()
        return CheckResult.blocked_by("pytest -q 尚未通过；不能宣布完成")

    gate = StopGate(checks=(must_pass_tests,), block_cap=8)
    model = StopDemoModel()
    loop = build_guarded_loop(
        model, ToolRegistry(), gate=gate,
        on_event=lambda event, payload: events.append((event, payload)),
    )
    answer = loop.run("修复 bug 后收尾")
    tool_events = [payload for event, payload in events if event == "tool_result"]
    reason = json.loads(tool_events[0]["observation"])["reason"] if tool_events else "(无)"
    print("\n[5] Stop 检查（真实 Loop）：首次收尾被拦，stderr 回填为观察")
    print(f"    模型看到的不能结束原因：{reason}")
    print(f"    收到原因后继续 → 最终回答：{answer}；累计阻断 {gate.blocks} 次")

    # 6) 七类护栏：分层防御，任一层违反就 tripwire。
    pipeline = build_default_guardrails()
    names = [name for name, _ in pipeline.guardrails]
    pii_verdict = pipeline.run(
        "我想咨询退款，联系我 leader@example.com", {"topics": ("咨询",)}
    )
    risk = classify_risk("support_refund")
    risk_verdict = pipeline.run("退款", {"risk": risk, "approved": False})
    print(f"\n[6] 七类护栏：{names}")
    print(f"    含 PII 的输出 → {pii_verdict.layer} 拉响 tripwire：{pii_verdict.reason}")
    print(f"    高风险工具({risk}) → {risk_verdict.layer}：{risk_verdict.reason}")

    # 7) 无人值守五问 + 配置落盘：本地 hook 与 CI 用同一份检查。
    plan = UnattendedPlan(
        goal="重构 auth 模块并让测试变绿",
        definition_of_done="test_auth 全绿 + spec.md 逐条满足",
        self_check="pytest -q + Stop hook",
        boundaries=("worktree feature-auth", "只允许 push 到 feature-auth"),
        brakes=Brakes(max_turns=60, max_budget_usd=5.0),
        signoff="人审批 PR 后合并（分支保护）",
    )
    report = plan.preflight()
    settings = AgentSettings(
        allow=("Bash(./mvnw test)", "Bash(python -m pytest -q)"),
        ask=("Bash(git push *)",),
        deny=("Read(./.env)", "Read(./secrets/**)"),
        stop_check="python -m pytest -q 1>&2 || exit 2",
        pre_tool_use=(("Edit|Write|Read", "bash doc/ch11/hooks/scan-secrets.sh"),),
        post_tool_use=(("Edit|Write", "echo formatted"),),
    )
    path = settings.save(DOC_ROOT / "ch11" / "settings.json")
    print("\n[7] 无人值守五问：")
    for name, ok in report["checks"].items():
        print(f"    {name} = {ok}")
    print(f"    prompt 末行：{plan.render_prompt().splitlines()[-1]}")
    print(f"    配置落盘：{path.relative_to(PROJECT_ROOT)}（本地 hook 与 CI 同源）")


class _MeterDemoModel(ChatModel):
    """计量演示桩：返回固定 usage，不需要真 API Key（真实项目用 MeteringModel 包住模型即可）。"""

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        return ChatResponse(
            Message("assistant", "done"),
            usage={"input_tokens": 1000, "cached_tokens": 600, "output_tokens": 80},
        )


def show_performance() -> None:
    """第十二章上半场：路由 / effort / PTCC / 缓存成本审计 / 退避与 403。"""
    print("\n" + "=" * 60)
    print("[12.1] 性能与部署：配置即性能，先审计再放量")
    print("=" * 60)

    router = build_default_router()
    for kind in ("classify", "code", "research", "general"):
        route = router.pick(Task(kind, f"任务类型：{kind}"))
        print(f"  路由 {kind:9} -> {route.model:6} effort={route.effort}（{route.reason}）")

    config = ReasoningConfig(effort="high", mode="pro", verbosity="low")
    print(f"  推理配置：{config.as_request()}")
    print(f"  采样参数清理：{strip_sampling({'temperature': 0.7, 'top_p': 0.9, 'n': 1})}")
    print(f"  中途切 effort（前缀不动）：{config.configuration_update()}")
    print(f"  缓存断点：{cache_boundary([1, 2, 3, 4], prefix_len=2)}")

    print(f"\n[12.2] PTCC：4000 字符以上走程序化摘要 -> {ptcc_decision(12_000)}")
    registry = build_ptcc_registry(DOC_ROOT / "ch12")
    observation = registry.dispatch(
        ToolCall("ptcc1", "read_report", {"path": "report-sample.log"})
    )
    print(f"  读整份日志（9000+ 字符），模型只收到 {len(observation)} 字符摘要")
    print(f"  摘要头部：{observation[:150]}...")

    # 真实接入方式：MeteringModel 装饰器包住任何 ChatModel，usage 自动进 Meter
    meter = Meter()
    wrapped = MeteringModel(_MeterDemoModel(), meter)
    for _ in range(3):
        wrapped.chat([Message("user", "你好")])
    report = meter.report()
    print(f"\n[12.3] 三次调用审计：{report}")
    for finding in preflight_audit(meter, min_hit_rate=0.5, max_cost_usd=1.0):
        flag = "OK" if finding["ok"] else "FAIL"
        print(f"  [{flag}] {finding['check']}: {finding['detail']}")
    audit_path = DOC_ROOT / "ch12" / "audit_report.json"
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  审计报告已写入 {audit_path.relative_to(PROJECT_ROOT)}")

    sleeps: list[float] = []
    policy = RetryPolicy(attempts=3, base_delay=1.0, sleep=sleeps.append)
    tries = 0

    def flaky() -> str:
        nonlocal tries
        tries += 1
        if tries < 3:
            raise SlowDownError(retry_after=1.0)
        return "成功"

    print(f"\n[12.4] 429 退避：{policy.call(flaky)}，等待序列 {sleeps}")
    monitor = SafetyMonitor()
    print(f"  403 misalignment 动作：{monitor.observe(MisalignmentError('演示'))}（绝不重试）")
    print(f"  部署清单共 {len(deployment_checklist())} 项，见 doc/ch12/README.md")


def show_evaluation() -> None:
    """第十二章下半场：五组对照实验 + 可 diff 报告 + 基础设施噪音检查。"""
    print("\n" + "=" * 60)
    print("[12.5] 评测：先有基线，再谈优化")
    print("=" * 60)

    raw_cases = json.loads((DOC_ROOT / "ch12" / "eval_cases.json").read_text(encoding="utf-8"))
    cases = [
        EvalCase(
            item["id"],
            item["prompt"],
            expects=tuple(item.get("expects", [])),
            forbids=tuple(item.get("forbids", [])),
        )
        for item in raw_cases
    ]

    def agent_factory(variant: Variant):
        """演示用确定性被测体：按配置模拟不同缓存/成本表现（真实项目换成 AgentLoop）。"""
        def agent(case: EvalCase) -> RunOutcome:
            correct = not variant.name.startswith("A ")
            answer = case.expects[0] + "（演示回答）" if correct and case.expects else "wrong"
            return RunOutcome(
                case.id,
                answer,
                tokens=1000,
                cached_tokens=600 if variant.config.cache else 0,
                cost_usd=0.002 if variant.config.cache else 0.004,
                latency_ms=20.0 if not variant.config.compaction else 24.0,
            )

        return agent

    runner = EvalRunner(
        cases, AssertionJudge(), infra=InfraConfig(cpu=2, memory_mb=4096, image="python3.12")
    )
    report = runner.evaluate(agent_factory)
    print(report.render_table())
    print(f"\n  同配置重跑稳定性：{compare_infra(report, report)}")
    for advice in read_table(report):
        print(f"  读表建议：{advice}")
    print(f"  最优成功率：{report.best_by('success').variant}")

    path = DOC_ROOT / "ch12" / "eval_report.json"
    path.write_text(json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  报告已写入 {path.relative_to(PROJECT_ROOT)}（可进版本库做 diff）")
    print("  Loop 仍未改一行：评测靠 agent_factory 注入，Loop/Agent/Mock 都能同台比较")


def show_frontier() -> None:
    """第十三章演示：共识 / 方法论 / 六周路线 / 反模式体检——把全书串起来。

    这一章没有新能力层，所以演示的是「静态知识结构化 + 体检器扫真实文件」：
    前十二章写的代码在这里被反过来审视一遍，看有没有踩教案 13.4 的坑。
    """
    print("\n" + "=" * 60)
    print("[13.1] 趋势共识：两家的架构共识，每条映射到本项目模块")
    print("=" * 60)
    print(consensus_table())
    print(f"  共 {len(CONSENSUS)} 条共识（教案 13.1 的七条）")

    print(f"\n[13.2] 方法论一句话：{METHODOLOGY_ONE_LINER}")
    for part in methodology_breakdown():
        print(f"  · {part.keyword}（{part.chapters}）：{part.explanation}")

    print("\n[13.3] 六周进阶路线")
    print(roadmap_table())

    print("\n[13.4] 反模式体检：扫本项目真实文件（能自动查的才查，其余标 SKIP）")
    audit = audit_project(PROJECT_ROOT)
    print(audit.render())
    print(f"  结论：passed={audit.passed}，踩坑 {len(audit.violations)} 项"
          f"，自动检查 {audit.as_dict()['auto_checkable']} 项")

    # 报告落盘：和 ch12 的 eval_report.json 一样可进版本库做 diff。
    report_path = DOC_ROOT / "ch13" / "audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(audit.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  体检报告已写入 {report_path.relative_to(PROJECT_ROOT)}（可进版本库做 diff）")

    print("\n[13.5] 全书收束")
    closing = final_summary()
    print(f"  主线：{closing.mainline}")
    print(f"  达成：{closing.achieved_when}")
    print("  这一章 Loop 仍未改一行：收束层只读文件、输出报告，不碰运行时")


def _reset_harness_files() -> None:
    """把 doc/ch10 的功能清单与进度日志重置到初始态，保证演示幂等。

    为什么重置：Harness 演示会标记功能完成、追加进度；不重置的话第二次运行
    看到的就是"全完成"状态，看不出"一次只做一个功能"的过程。
    init.sh 是只读样例，不动。
    """
    root = DOC_ROOT / "ch10"
    root.mkdir(parents=True, exist_ok=True)
    initial_features = [
        {
            "id": "F1",
            "description": "搭建最小 Agent Loop：模型说 → 执行工具 → 观察回填 → 再问模型",
            "passes": True,
        },
        {
            "id": "F2",
            "description": "接入工具层：严格 schema + 参数校验 + 错误自愈",
            "passes": True,
        },
        {
            "id": "F3",
            "description": "接入子代理：委派独立子任务，主窗口只收精炼摘要",
            "passes": False,
        },
        {
            "id": "F4",
            "description": "接入 Harness：功能清单 + 进度日志支持跨窗口续作",
            "passes": False,
        },
    ]
    (root / "feature_list.json").write_text(
        json.dumps({"version": 1, "features": initial_features}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (root / "progress.txt").write_text(
        "[1] 初始化 Agent：搭好环境，展开功能清单，4 项全部标记 passes=false\n"
        "[2] F1 完成：最小 Loop 三个不变量已验证；剩余 3 项\n"
        "[3] F2 完成：严格 schema 与校验自愈已通过 22 项测试；剩余 2 项\n",
        encoding="utf-8",
    )


def run_demo() -> None:
    """内置演示：Loop / 工具 / 上下文 / 记忆 / MCP / Skills / 子代理 / Harness / 护栏 / 评测 / 收束。"""  # noqa: E501
    model = model_from_env()
    print("=" * 60)
    print("py-agent-lab · 第 13 章 前沿收束 + 性能评测 + 确定性约束 + 子代理 + Harness + Loop")
    print("=" * 60)
    chat(model, "现在几点？", context=ContextWindow(keep_recent=1))
    print("\n" + "-" * 60)
    chat(model, "计算 (1+2)*3")
    show_tool_engineering()
    show_file_tool()
    show_context_engineering()
    show_memory_session()
    show_context_policy()
    show_memory_tools()
    show_mcp()
    show_skills()
    show_subagents()
    show_guardrails()
    show_performance()
    show_evaluation()
    show_frontier()


if __name__ == "__main__":
    run_demo()
