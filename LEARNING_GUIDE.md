# 学习总纲：从 Java 编程到 Python + AI Agent

> 这份文档是"怎么学"的说明书。代码是练手材料，`toyharness/docs/md/` 是教材。
>
> **仓库当前保留第 01–10 章的代码**（协议 + 模型 + Agent Loop + 提示词层 + 工具层 + 上下文层 + 会话记忆 + 三原语整合 + 自主记忆工具 + MCP 协议栈 + Skills 技能层 + 子代理与 Harness + 框架对照）。下表是完整路线，学到哪一章就把那一章的代码加回来——学完一章，提交一章。

---

## 一、先建立整体判断

你已有的 Java 经验不是包袱，是优势：Agent 工程里的**接口抽象、依赖注入、责任链、策略模式、配置外置、分层架构**，和 Java 后端完全同构。真正陌生的只有两件事：

1. **Python 这门语言的表达方式**（没有大括号、没有显式类型、包管理完全不同）；
2. **Agent 的运行范式**（不是"调用一个 API 拿结果"，而是"模型在循环里根据反馈调工具"）。

所以学习顺序必须是：

```
第 1 步：手写最小 Loop（ch01+ch02+ch04）→ 看懂 Agent 是什么
第 2 步：逐章往 Loop 上包能力（ch03, ch05-11）→ 看懂工程约束
第 3 步：用框架实现同一件事 → 看懂生态在替你做什么
第 4 步：部署与评测（ch12-13）
```

**不要反过来**：先学 LangChain，你只会记得 `AgentExecutor.invoke()`，永远不知道里面转了几圈。

> **演示数据看 `doc/`**：`make run` 读写的真实文件都在项目根的 `doc/` 下（不是临时目录，跑完就能打开看）。
> ch04 的读取样例、ch06 的会话快照、ch07 的记忆笔记、ch09 的技能包各占一个子目录；
> 路径用 `__file__` 定位、与当前目录无关，写文件的演示每次先重置，反复运行输出一致。详见 `doc/README.md`。

---

## 二、Java → Python 心智映射表

先看这张表，能省掉一半的"这玩意儿怎么对应我熟悉的东西"。

| 你熟悉的 Java | 这里的 Python | 关键差异 |
|---|---|---|
| `pom.xml` + Maven | `pyproject.toml` + `uv` | `uv sync` ≈ `mvn dependency:resolve`；`uv run` 自动激活 `.venv` |
| `src/main/java/com/x/y` | `src/agentlab/kernel/` | 包 = 文件夹 + `__init__.py`；`src` layout 避免自己导入自己 |
| `interface` / `abstract class` | `ABC` + `@abstractmethod` | 也可以完全不声明（duck typing），但教学代码建议写清楚 |
| DTO / `record` | `@dataclass` | 自动生成 `__init__`/`__repr__`/`__eq__`；`frozen=True` ≈ record |
| `List<String>` / `Map<String,Object>` | `list[str]` / `dict[str, Any]` | 只是**类型提示**，运行时不强制 |
| `Optional<T>` / `null` | `T \| None` / `None` | `None` 是唯一空值；`True/False` 大写开头 |
| 构造器重载 | 默认参数 / `@classmethod` | Python 不支持同名方法重载 |
| `static` 方法 | `@staticmethod` / `@classmethod` | 后者第一个参数是 `cls` |
| `private` | `_name`（约定） | 没有真正的访问控制，靠自觉 |
| `equals` / `==` 引用比较 | `==` / `is` | `is` 才比较身份（对标 Java `==`） |
| `try-catch-finally` | `try-except-finally` | 异常是 `raise XxxError(...)` |
| `Logger.info(...)` | `print(...)` / `logging` | 教学阶段用 print 看链路最直观 |
| `String.format` | f-string：`f"{x}"` | 3.6+ 的语法，最常用 |
| `Stream` + `collect` | 列表推导式 `[f(x) for x in xs]` | 更短，也更容易滥用 |
| lambda 表达式 | `lambda x: x+1` 或普通函数 | 函数是"一等公民"，可以当参数传 |
| JUnit `@Test` + `assertEquals` | `pytest` 里裸写 `assert x == y` | 不需要断言库 |
| Jackson / Bean Validation | `pydantic` | `BaseModel` + 自动校验 + `model_dump()` |
| Spring `@ConfigurationProperties` | `pydantic-settings` | 读 `.env` / 环境变量 |
| OkHttp / RestTemplate | `httpx` | `client.post(url, json=payload)` |
| Spring Boot | `FastAPI` + `uvicorn` | 第 12 章再用 |
| `CompletableFuture` | `async/await` | 第 12 章性能优化时再学 |
| `main()` | `if __name__ == "__main__":` | 模块被导入时不执行 |

**一句话记忆**：Java 是"先声明类型，编译器帮你检查"；Python 是"先写逻辑，类型提示给人和工具看"。

---

## 三、Python 生态地图（你需要知道的框架/工具）

按"什么时候用"排序，不要一次全装：

| 类别 | 工具 | 对标 Java | 什么时候引入 |
|---|---|---|---|
| 包管理 | **uv** + `pyproject.toml` | Maven / Gradle | 第 0 天，本项目已配好 |
| 测试 | **pytest** | JUnit | 第 1 章，写验收测试 |
| 数据建模 | **dataclasses**（标准库） | POJO / DTO | 第 1 章，手写协议层 |
| 数据校验 | **pydantic v2** | Jackson + Bean Validation | 手写协议完成后，第 1 章对照 |
| HTTP | **httpx** | OkHttp | 第 1 章，手写 OpenAI 客户端 |
| 配置 | **pydantic-settings** | @ConfigurationProperties | 接真实模型时 |
| 静态检查 | **ruff** | Checkstyle + Spotless | 随时，`make lint` / `make fmt` |
| LLM SDK | `openai` / `anthropic` 官方 SDK | 官方 Java SDK | 手写客户端完成后对照 |
| Web 服务 | **FastAPI** + uvicorn | Spring Boot | 第 12 章 |
| Agent 框架 | LangChain / LangGraph / OpenAI Agents SDK | 无直接对标 | **最后**才看，当对照材料 |
| 异步 | `asyncio` | 线程池 / CompletableFuture | 第 12 章 |

> 关于 LangChain 之类的框架：它们解决的是"生态复用和编排抽象"，不是"Agent 原理"。你手写完 Loop 之后再看，半小时就能看明白；反过来学，三个月还在查 API。

---

## 四、13 章学习路线（与 toyharness 严格对齐）

| 章 | 教案 (`toyharness/docs/md/`) | 本项目代码 | Python 知识点 | 验收标准 |
|---|---|---|---|---|
| 01 ✅ | `01-对接LLM.md` | ✅ `kernel/protocol.py`、`kernel/model.py`、`framework/*` | dataclass、typing、ABC、httpx、pydantic | 能手写请求/响应协议，Mock 与真模型可切换 |
| 02 ✅ | `02-最小AgentLoop.md` | ✅ `kernel/loop.py`（含工具分派、事件、保险丝） | 列表 append、for 循环、回调参数、函数作参数 | 能解释三个不变量，能给 Loop 加事件日志 |
| 03 ✅ | `03-提示词层.md` | ✅ `kernel/prompt.py`（四段 system + few-shot，接入 Loop） | 多行字符串、f-string、生成器展开、tuple 不可变、闭包 | 能说清"静态放前动态放后"和"工具清单不写进 system prompt" |
| 04 ✅ | `04-工具层.md` | ✅ `kernel/tool.py`（严格 schema + 参数校验 + 错误自愈 + 边界处理；`loop.py` re-export 保持兼容） | JSON Schema、dict 查表、** 展开、Path、enum、类型判断陷阱 | 能解释 additionalProperties/enum 的作用，能加一个带校验的工具 |
| 05 ✅ | `05-上下文设计.md` | ✅ `kernel/context.py`（五类统计 + Clearing + Compaction + 前缀审计 + ContextProvider 协议） | 字符串处理、dataclasses.replace、切片、Sequence、Protocol | 能统计五类 token 占比，说清"裁剪视图但不改历史" |
| 06 ✅ | `06-会话记忆.md` | ✅ `kernel/memory.py`（Trimming + 摘要 Prompt + 模型摘要 + 折叠 + 里程碑 + JSON 持久化） | Counter、classmethod、pathlib、JSON 读写、UTC 时间戳 | 能说清 Trimming 与 Summarization 的权衡，重启进程后历史不丢 |
| 07 ✅ | `07-上下文管理三原语.md` | ✅ `kernel/policy.py`（profiling + ContextPolicy + 白名单 Clearing + 组合编排）、`kernel/memory_tool.py`（六操作 + 路径穿越防护 + 工具注册） | classmethod、frozen dataclass、Protocol、is_relative_to、闭包 | 能按 profiling 结果选策略，说清 exclude_tools 与 clear_at_least 的取舍 |
| 08 | `08-MCP.md` | `kernel/mcp.py` | subprocess、JSON-RPC、stdio、Protocol | 能连一个 stdio MCP server、列工具并接进 Loop |
| 09 | `09-Skills.md` | `kernel/skills.py` | frontmatter、Path/rglob、subprocess | 三层渐进式披露生效，脚本可确定性执行 |
| 10 ✅ | `10-子代理与多智能体.md` | ✅ `kernel/subagent.py`（spawn/fork 隔离 + 只回摘要 + 并发/递归防护 + 委派工具 + Harness 跨窗口续作） | ThreadPoolExecutor、闭包绑定、replace、JSON 状态文件 | 子 Agent 有独立上下文，主窗口只收摘要；能说清 Harness 为什么用 JSON 功能清单 |
| 11 ✅ | `11-工程与确定性约束.md` | ✅ `kernel/guardrails.py`（权限 allow/ask/deny + Hooks + Sandbox + Stop 检查 + 七类护栏 + 无人值守五问 + settings 渲染） | 异常层级、白名单、风险分级、装饰器模式、frozen dataclass | 白名单外命令需要人工确认；Stop 检查能拦住"过早宣布完成" |
| 12 ✅ | `12-性能部署与评测.md` | ✅ `kernel/performance.py`（路由/effort/PTCC/Meter 审计/退避与 403）、`kernel/evaluation.py`（断言与 LLM 裁判/五组对照/冻结基础设施/读表决策） | Protocol、装饰器、frozen dataclass、TypeVar、带默认参数的注入 | 能说清 PTCC 与 Clearing 的分工；五组对照报告能落盘做 diff |
| 13 ✅ | `13-前沿展望.md` | ✅ `kernel/frontier.py`（七条共识映射/方法论拆解/六周路线/八类反模式 + 扫文件的体检器/全书收束） | 结构化静态知识、Callable 探针、frozen dataclass、Path 扫描 | 能说清全书主线；体检器能自动标出踩坑项，其余如实标 SKIP |
| 附录 | `附录-术语速查路径.md` | 随时查 | 术语表 | 遇到术语就查，不硬记 |

**每章的固定动作**（很重要）：

1. 读教案对应章节，摘 3 个你觉得最关键的句子；
2. 打开本项目对应代码，找出这 3 句话分别落在哪几行；
3. 改一处代码（加工具、改 prompt、改阈值），跑 `make test`；
4. 在 `lessons/README.md` 对应行打勾或写一句笔记。

---

## 五、第 01–13 章怎么走（当前仓库范围）

### Day 1 — 先看一次调用（ch01）
```bash
cd py-agent-lab
make init
make run
```
看输出里每一步的 `finish_reason` 与 `tool_calls`。对照 `kernel/protocol.py` 的三个 dataclass，把"一次 chat 调用"的数据流在纸上画一遍。

### Day 2 — 拆开看协议（ch01）
读 `kernel/protocol.py`，注意 `Message` 的 `tool_calls` 为什么用 `field(default_factory=list)`。读 `kernel/model.py` 的 `MockChatModel`，看它如何根据关键词返回工具调用协议（`finish_reason="tool_calls"`）。

### Day 3 — 手写请求体（ch01）
读 `OpenAiChatModel._to_dict()`，理解一条 `Message` 怎么变成 OpenAI 协议的 JSON（尤其 `tool_calls` 里的 `function.arguments` 要 `json.dumps`）。给 `tests/test_ch01.py` 加一条断言。

### Day 4 — 读教案 + 对照框架（ch01）
读 toyharness 的 `01-对接LLM.md`。然后看 `framework/pydantic_model.py` 和 `framework/openai_sdk_model.py`，回答一个问题：**框架替我省了哪几行代码，又多引入了什么概念？**

### Day 5 — 循环转起来（ch02）
读 `kernel/loop.py` 的 `AgentLoop.run()`，把 `make run` 的输出对照五步：构造 user 消息 → 问模型 → append 模型消息 → 执行工具并 append `role="tool"` 观察 → 模型停则收敛。然后读教案 `02-最小AgentLoop.md`，把三个不变量抄一遍。

### Day 6 — 拆开 Loop（ch02）
看 `ToolRegistry.dispatch()`：未知工具和抛异常为什么都变成字符串？看 `on_event` 回调和 `tests/test_ch02.py` 的 `ScriptedModel`：怎么不联网就测出两轮历史长度 `[1, 3]`？**自己加一个事件类型**，在 `demo.py` 的 `log()` 里打印出来。

### Day 7 — 换真模型（可选）
根目录建 `.env`（参考 `.env.example`）：
```text
AGENT_API_KEY=sk-xxxx
AGENT_BASE_URL=https://open.bigmodel.cn/api/paas/v4
AGENT_MODEL_NAME=glm-4.7
```
再跑 `make run`，观察真实模型是否按同样协议调工具、Loop 是否照样收敛。**协议和 Loop 不变，只换了大脑**——这是前两章最重要的体会。

### Day 8 — 提示词层长什么样（ch03）
读 `kernel/prompt.py` 的 `build_system_prompt()`：角色 / 工作方式 / 边界 / 输出四段是怎么拼成一段 Markdown 文本的。注意 `enumerate(workflow, 1)` 从 1 编号、`*(...)` 把生成器展开进列表——两个 Java 里没有的写法。对照教案 `03-提示词层.md` 3.2 节的模板，找出四段分别落在哪几行。

### Day 9 — 静态放前、动态放后（ch03）
读 `PromptLayer.build_messages()`：为什么返回 `[system, ...examples, user]` 这个顺序？为什么每次造新列表而不复用？跑 `tests/test_ch03.py`，看 `test_build_messages_static_first_dynamic_last` 和 `test_build_messages_returns_fresh_list` 怎么把这两条钉死。再读 `tool_use_example_prompt()`，理解少样本示例为什么要覆盖完整工具往返。

### Day 10 — 提示词层接入 Loop（ch03）
读 `AgentLoop.run()` 开头那段三元表达式：配了 `prompt` 就从 `[system, 示例, user]` 起跑，没配就退回裸 `[user]`——这就是第 02 章行为不被破坏的原因。对照 `test_loop_with_prompt_puts_system_first` 和 `test_loop_without_prompt_keeps_ch02_behavior` 两条测试，体会"加一层但不推翻不变量"。最后读教案 3.1 节，说清 Prompt Engineering 与 Context Engineering 的层级关系。

### Day 11 — 工具定义工程（ch04）
读 `kernel/tool.py` 的 `ToolSpec.as_schema()`：为什么 `strict=True` 时自动加 `additionalProperties: False`？再看 `build_support_registry()` 里退款工具的描述——"仅当用户明确要求退款且已确认订单号时调用"就是在落实教案 4.1.2 的"写清何时用/何时不用"。跑 `make run`，看演示里打印的严格 schema。

### Day 12 — 参数校验与错误自愈（ch04）
读 `ToolRegistry._validate()`：它按 JSON Schema 检查四类错误（缺字段、多字段、类型错、枚举错），每类都返回 `ok=false` 的结构化观察。特别注意 `bool` 是 `int` 子类的陷阱——`integer` 校验必须显式排除 `True/False`。对照 `tests/test_ch04.py` 的四条校验测试，自己给 `calculator` 加一个新校验规则。

### Day 13 — 边界处理与向后兼容（ch04）
读 `safe_read_file()`：截断长度 + `truncated` 标记 + 不存在时返回可操作错误，这三点就是教案 4.4 的"边界处理 + 错误自愈"。再看 `loop.py` 顶部那组 re-export——工具层搬走了，但 `from agentlab.kernel.loop import ToolRegistry` 依然能用，这就是"分层但不破坏调用方"。最后读教案 4.3 的 ACI 五原则，回答：为什么工具描述要写"何时不用"？

### Day 14 — 看清窗口里有什么（ch05）
读教案 5.1 / 5.2：Context Rot、Attention Budget、五类上下文。然后读 `kernel/context.py` 的 `estimate_tokens()` 与 `analyze_context()`——前者用"中文一字一 token、英文四字符一 token"的启发式，后者把一次请求拆成 System/Tools/Examples/History/External。跑 `make run` 末尾的上下文展示，看 history 占比往往最高。**关键体会**：优化的第一步是看清楚，不是凭感觉塞。

### Day 15 — 两把手术刀（ch05）
读 `clear_tool_results()` 与 `compact()`：Clearing 把旧 tool 结果换成占位文本但保留 `tool_call_id`，Compaction 把中段蒸馏成一条 system 摘要。两份代码都用 `dataclasses.replace` 造新 Message，**从不原地改历史**——对照 `test_clear_does_not_mutate_original_history` 体会为什么这条是铁律。思考：教案 5.8.5 说 Clearing 零推理成本、Compaction 要花一次 LLM 调用，什么时候该用哪个？

### Day 16 — 保住前缀 + 接入 Loop（ch05）
读 `split_prefix_suffix()` 与 `audit_prefix()`：前者切出稳定前缀/可变后缀（缓存断点的位置），后者抓 `prefix_mismatch`。再看 `loop.py` 的 `run()`：每轮发模型前调 `context.prepare()` 派生视图，但 history 仍只 append。对照 `test_loop_without_context_keeps_ch02_behavior`——**加一层优化，旧行为一行没破**。最后读教案 5.6，回答：为什么改写早期历史会毁缓存又丢推理？

### Day 17 — 为什么要管理会话记忆（ch06）
读教案 6.1 / 6.2：五大收益、Trimming 的优缺点。然后读 `kernel/memory.py` 的 `trim()`：为什么以 user 消息为轮次边界？为什么 `protected_prefix` 要单独传？对照 `test_trim_keeps_recent_turns_with_full_round`，体会"整轮保留"比"按条数切"安全在哪。

### Day 18 — 摘要 Prompt 的九条原则（ch06）
读 `build_summary_prompt()`：教案 6.3.5 的九条原则哪些落在 prompt 文本里（用例特定、矛盾检查、时间流、分块、工具洞察、幻觉控制），哪些靠工程手段解决（模型选择、质量评估）。跑 `make run` 末尾的 [2]，看固定章节结构长什么样。再读 `rule_memory_summarizer()`，说清它为什么只能算"占位实现"。

### Day 19 — 模型摘要与折叠游标（ch06）
读 `LlmSummarizer`：一个 `@dataclass(frozen=True)` 的类怎么实现 `__call__()`，把 `ChatModel` 适配成 `MemorySummarizer`——Java 里就是 Adapter + Strategy 的组合。再看 `MemorySession._fold()` 与 `folded_count`：旧摘要为什么必须一起传？同一批消息为什么不能被摘要两次？对照 `test_context_does_not_summarize_same_messages_twice`。

### Day 20 — 组合策略、协议与持久化（ch06）
读 `MemorySession.prepare()` 三步：Clearing → 滑窗折叠 → `[前缀, 摘要, 近期原文]` 视图。再看 `context.py` 末尾的 `ContextProvider` 协议和 `loop.py` 的 `context` 字段：`ContextWindow` 与 `MemorySession` 都能注入，Loop 一行没改。最后读 `save_json()` / `load_json()`，跑 `make test` 与 `make run`，回答教案 6.6 的思考题：压缩产物为什么不该改写？

### Day 21 — 先测量，再决策（ch07）
读教案 7.5 / 7.7 的「决策纪律」：不要三件套全开。对照 `kernel/policy.py` 的 `ContextStats`：`observe()` 用 `dict.get(name, 0) + n` 计数，`report()` 用 `sorted(..., key=lambda kv: -kv[1])` 取 top N，`recommend()` 把决策表写成启发式。跑 `make run` 的三原语段，看 profiling 如何建议先开 Clearing。

### Day 22 — 策略配置与白名单 Clearing（ch07）
读 `ContextPolicy`：为什么 `frozen=True` + `exclude_tools: tuple`（浅冻结的坑，第 06 章讲过）；`research()` / `support()` 两个 classmethod 预设如何落实「按场景收窄」。再读 `clear_with_policy()`：为什么要用 `_call_names()` 把 `tool_call_id` 关联回工具名？`exclude_tools` 保护的是什么？`clear_at_least` 为什么宁可「不清」也不「少清」（缓存前缀失效代价）？对照 `test_clear_at_least_skips_small_clears`。

### Day 23 — 组合编排与压缩铁律（ch07）
读 `apply_policy()`：先 Clearing 再 Compaction 的顺序为什么不能反（先降噪，摘要质量更高）；两个阈值为什么独立判断。再读 `build_compact_instructions()`，与教案 7.2.3 逐条对照。`test_compaction_output_is_passed_through_untouched` 钉住教案 7.2.7 的铁律：**压缩产物是机器状态，原样透传，不做二次编辑**。

### Day 24 — 自主记忆与安全边界（ch07）
读 `kernel/memory_tool.py`：这是与第 06 章完全不同的路线——记忆由**模型自己决定**何时读写。`MemoryStore` Protocol 与 `FileMemoryStore` 是结构化接口（没写 implements 但 `isinstance` 成立）。重点读 `_guard_path()`：`resolve()` + `is_relative_to()` 如何挡住 `../../etc/passwd` 和符号链接逃逸。最后读 `build_memory_registry()` 的描述字段，体会「何时用 / 何时不用」如何写进 schema。

### Day 25 — JSON-RPC 与无状态（ch08）
读 `kernel/mcp.py` 开头的 `jsonrpc_request/result/error`：信封长什么样、为什么通知不带 id、`_meta` 为什么让 server 不必记住握手状态。对照教案 8.2.2 的分层图：内层 JSON-RPC 数据层、外层 stdio / Streamable HTTP 传输层。跑 `test_jsonrpc_envelope_helpers` 与 `test_unknown_method_and_invalid_envelope`。

### Day 26 — 三原语与分页（ch08）
读 `SimpleMcpServer` 的 `_handle_tools_list`、`_handle_tools_call`、`_handle_resources_list/read`、`_handle_prompts_list/get`。Tools 是「调用」，Resources 是「读取」，Prompts 是「模板」。为什么 `tools/list` 要 cursor 分页 + `ttlMs` 缓存提示？教案 8.2.4 说工具列表是 **prompt 前缀的一部分**——一次枚举几百个工具既费上下文又砸缓存。

### Day 27 — 传输层与 Host 桥接（ch08）
读 `InProcessMcpTransport` 与 `StdioMcpTransport` 的对比：后者用 `subprocess.Popen` + 行分隔 JSON，stdout 是协议通道、日志只能走 stderr。再读 `McpClient.list_tools()` 的缓存判断：`time.monotonic()` 对应 Java 的 `System.nanoTime()`。最后读 `McpHost.tool_registry()`：两个 server 都有 `search`，靠 `mcp_<server>_<tool>` 前缀共存；`mcp_tool_spec()` 把 MCP 定义转成第 04 章的 `ToolSpec`，**Loop 一行没改**。跑 `make run` 的 MCP 段，看真实子进程往返。

### Day 28 — 代码执行模式与选型（ch08）
读 `render_code_api_stub()` / `build_code_api_index()`：把工具清单物化成虚拟文件树，模型按需读签名、写代码调用——教案 8.2.7 的 150K → 2K token 就是这么省的。再读教案 8.3 的决策口诀：够不着外部系统 → MCP；够得着但不会做 → Skills（第 09 章）；常常是两者组合。注意时效提示：2026-07-28 版已弃用 Roots / Sampling / Logging。

### Day 29 — SKILL.md 与元数据目录（ch09）
读 `parse_frontmatter()`：只解析 `key: value` + 缩进续行，30 行手写解析器代替 PyYAML——教学内核保持依赖最小。`SkillMeta.catalog_line()` 说明为什么 description 是**触发开关**：模型靠它决定要不要激活技能（和第 04 章工具描述同一条纪律）。跑 `make run` 的 Skills 段，看目录里只有几十 token。

### Day 30 — 三层渐进式披露（ch09）
读 `SkillRegistry.discover()` / `catalog_prompt()` / `load()` / `read_file()`：① 元数据常驻 → ② 正文按任务加载 → ③ 捆绑文件按指令再读。对照 `status()` 的 `saving_ratio`——它比较的是「只付目录常驻成本」与「目录 + 全部正文一次性塞进窗口」（分母是 `full_load_tokens`，不是 `all_body_tokens`）。演示里三个数都打印出来，可以拿 `1 − catalog/full_load` 验算百分比。再读教案 9.1.2 的金句：有文件系统与代码执行工具的 Agent，技能可捆绑的上下文量「实际上是无界的」。

### Day 31 — 捆绑脚本换确定性（ch09）
读 `run_script()` 的三层安全边界：只允许 `scripts/` 内已存在的 `.py`、`_guard_path()` 防穿越、`subprocess.run` 传参数列表 + `shell=False` + 超时。这对应教案 9.1.3：用一次确定性脚本替代模型用 token 生成排序逻辑。对照 `test_bundled_script_is_deterministic_and_filtered`——同输入必须同输出。

### Day 32 — 注册进 Loop 与选型（ch09）
读 `build_skill_registry()`：四个工具都带 `skill` 枚举参数，幻觉技能名在 schema 校验阶段就被挡下；`SkillUseModel` 测试证明模型触发 `skill_load` 后 Loop 照常收敛。最后读教案 8.3 / 9.1.4 的决策与安全：够不着 → MCP，不会做 → Skills，常组合；只从可信来源安装技能，重点审计捆绑代码与「连接外部网络」的指令。

### Day 33 — spawn：上下文隔离（ch10）
读 `SubagentRunner._run_child()`：子代理是一个**全新的 AgentLoop**，history 是函数内局部变量，返回即销毁——主 Agent 只拿到 `SubagentResult.summary`，看不到子窗口的工具往返。对照 `test_main_loop_never_sees_child_tool_observations`：用记录型模型断言主窗口的消息里没有子代理的观察。读教案 10.0 的两笔账：性能 +90.2%，token ×15。

### Day 34 — fork、递归与并发（ch10）
读 `SubagentSpec.build_prompt()`：fork 把父窗口快照塞进 `PromptLayer.examples`（静态前缀），`tuple(inherited)` 保证父子历史分叉不共享。再读 `_run_child()` 的 `depth >= max_depth` 守卫与 `condense()` 摘要上限（教案 10.1.3 的 1000–2000 token）。`run_many()` 用 ThreadPoolExecutor + `executor.map` 保序，靠 `_lock` 记录并发峰值；对照 `test_run_many_respects_concurrency_limit`——用带延迟的模型桩证明上限真的生效。

### Day 35 — 委派工具与闭包陷阱（ch10）
读 `build_delegation_registry()`：把每个子代理注册成 `delegate_<name>` 工具，"派给谁"由模型决定（handoff 的最小实现）。重点看 handler 的默认参数 `_spec=spec`——for 循环里定义函数会 late-bind 到最后一个 spec，这是 Python 高频坑（Java lambda 没有）。对照 `test_delegation_handler_binds_each_spec`。

### Day 36 — Harness 跨窗口续作（ch10）
读 `FeatureList` / `ProgressLog` / `HarnessSession`：功能清单用 **JSON 且只允许改 `passes`**（`mark_passed()` 用 `replace` 生成新对象），进度日志追加写，`onboard()` 是新会话固定上手流程，`finish()` 用 `premature_victory` 拒绝过早宣布胜利。对应教案 10.2.2 的两 Agent 方案与 10.2.4 的上手清单。跑 `make run` 的第十章段，打开 `doc/ch10/` 看落盘的清单与进度——跨窗口记忆的本质是**把工作状态显式化为文件**，不靠模型记住。

### Day 37 — 确定性 vs 非确定性（ch11）
读 `rule_placement()` 与教案 11.2 的表格：**「允许例外」的规则给模型判断（prompt/CLAUDE.md），「零例外」的规则搬进框架强制层（hooks/deny/sandbox/测试/CI）**。这是全书最重要的判断框架之一——先问自己"这条规则有合理例外吗"，再决定写在哪。对照 `test_rule_placement_golden_rule`。

### Day 38 — 权限 deny 与 Sandbox 双保险（ch11）
读 `PermissionPolicy.check()`：顺序是 **deny 先判且无视 mode → allow → ask → 默认拒绝**。教案 11.4.2 的关键事实是 `deny` 在 `bypassPermissions` 下也生效，所以 `.env` 禁令必须放这里。再读 `Sandbox.check()`——deny 只拦"识别到的读取"（`cat .env`），拦不住"脚本真的打开文件"，所以要 OS 级沙箱兜底。对照 `test_deny_wins_in_every_permission_mode` 与 `test_sandbox_blocks_path_traversal`。

### Day 39 — Hooks、Stop 检查与七类护栏（ch11）
读 `HookRegistry.run()` 的 `on_failure="block"`（hook 自己崩了也要挡，fail-closed），以及 `GuardedToolRegistry.dispatch()` 的门禁顺序：权限 → 沙箱 → PreToolUse → 第 04 章校验+handler → PostToolUse。重点读 `StopHookModel.chat()` + `build_stop_check_tool()`：模型想收尾时先跑检查，exit 2 就**伪造一次工具调用**把 stderr 回填成观察，Loop 一行不改却实现了 Stop hook 的阻断——对照 `test_build_guarded_loop_stop_hook_end_to_end` 看这个闭环。最后读 `build_default_guardrails()` 的七层链与 `TripwireError`（违反即中断），以及 `UnattendedPlan.preflight()` 的五问体检。Java 类比：整套就是 FilterChain + HandlerInterceptor + 门禁。

### Day 40 — 配置即性能：路由与 effort（ch12）
读 `build_default_router()`：规则是 `(谓词, 路由)` 数据列表，第一条命中即短路——分类走小模型、编码走中档、研究走强模型，未知负载兜底中档。读 `ReasoningConfig`：effort / pro / verbosity 三件事相互独立；推理开启时用 `strip_sampling()` 去掉 `temperature`/`top_p`；对话中途切 effort 用 `configuration_update()` 插一条 input 项，**不改请求级 effort 以保住缓存前缀**。对照 `test_router_picks_by_kind` 与 `test_retry_policy_backs_off_on_slow_down`。

### Day 41 — PTCC 与缓存成本审计（ch12）
读 `ProgrammaticTool.run()`：producer 产生完整数据，summarizer 只把摘要交给模型——**从源头挡在窗口外**，与第 05 章"放进来再清掉"的 Clearing 正好互补；注意失败路径必须原样回传错误码，别把"读不到"包装成"摘要成功"。读 `Meter.absorb()/report()`：token / 缓存命中 / 写入溢价 / `prefix_mismatch` 全部来自服务端 usage，`hit_rate = cached / max(input, 1)`；`preflight_audit()` 把教案 12.11 的判读指南变成可执行检查。对照 `test_ptcc_registry_reads_head_but_blocks_traversal` 和 `test_meter_cost_formula`。

### Day 42 — 可复现评测：五组对照与噪音（ch12）
读 `EvalRunner.evaluate()`：同一个评测集按 `DEFAULT_VARIANTS` 跑五组，判定器（`AssertionJudge` / `LlmJudge`）注入、被测 agent 通过工厂注入——和 Loop 一样的"面向接口"。读 `build_context()`：变体的布尔开关被翻译成已有的 `ContextWindow` / `MemorySession`，不重写三原语。重点读 `InfraConfig` 与 `compare_infra()`：Agentic 评测里环境是解题过程的一部分，跨模型对比前先空载对照，否则"更大的 VM"会伪装成能力提升。跑 `make run` 的第十二章段，打开 `doc/ch12/eval_report.json` 看可 diff 的报告。

### Day 43 — 趋势收敛：把共识映射到代码（ch13）
读 `kernel/frontier.py` 的 `CONSENSUS`：教案 13.1 的七条共识被拆成「主张 + 证据 + 模块」三段，`module` 字段指向本项目具体文件——这是全书第一次把"设计哲学"变成可追溯的结构化数据。对照 `consensus_table()` 看怎么把宽表收窄成两列以便 diff。留意这一章的性质：**不引入新能力层，Loop 一行不改**，它是对前十二章的"反向审视"。

### Day 44 — 方法论与六周路线（ch13）
读 `METHODOLOGY_ONE_LINER` 与 `methodology_breakdown()`：教案 13.2 的一句话被拆成「最小高信号窗口 / 不可变边界 / 框架强制」三要素，各自映射到章节——把一句读后感变成可判定的知识。读 `SIX_WEEKS` / `roadmap_table()`：教案 13.3.1 的六周路线，`chapters` 存成 `tuple[str, ...]` 而非字符串，为的是能回答"哪几周用到 ch05"这类查询。这一节全是 immutable 数据（frozen dataclass + tuple），体验"静态知识也该有类型"。

### Day 45 — 反模式体检：把避坑交给机械层（ch13）
读 `ANTI_PATTERNS` 与 `audit_project()`：教案 13.4 的八条反模式，五条带 Callable 探针（CLAUDE.md 行数、评测基线、模型路由、确定性约束、无人值守刹车），`audit_project(root)` 扫真实文件返回 `ProjectAudit`。重点读两个诚实设计：①没有探针的三条如实标 `auto_checked=False` / SKIP，不假装自动化；②CLAUDE.md 探针在文件不存在时判 PASS——没用这个约定就不算违规。最后读 `final_summary()` 与教案 13.5 对照，跑 `make run` 看第十三章段，打开 `doc/ch13/audit.json` 看体检报告如何做 diff。

---

## 六、Java 老手最容易踩的 Python 坑

1. **可变默认参数**：`def f(x=[])` 所有调用共享同一个列表 → 用 `None` 或 `field(default_factory=list)`。
2. **缩进即语法**：4 个空格，别混 tab；Java 里格式不规范能编译，Python 里直接语法错。
3. **`self`**：实例方法第一个参数必须写，调用时不用传。忘了写是最常见报错。
4. **`None` 与 falsy**：`if x:` 时 `0`、`""`、`[]`、`None` 都是 false。要判空用 `if x is None:`。
5. **`is` vs `==`**：`is` 是身份（Java 的 `==`），`==` 是值相等（Java 的 `equals`）。
6. **类型提示不强制**：`list[str]` 只是提示，运行时传错不会自动报错。真要校验用 pydantic。
7. **导入路径**：必须用 `uv run` 或激活 `.venv`，否则 `import agentlab` 找不到（这是 `src` layout 的正常现象）。
8. **闭包晚绑定**：循环里创建 lambda 引用循环变量，会全指向最后一个值。用默认参数绑定。
9. **别全局 pip install**：所有依赖都进 `pyproject.toml`，用 `uv add xxx`。
10. **异常要兜在边界**：调用外部服务（模型、工具）失败时，要在边界把异常转成结构化结果或可见日志，不能让它无声地炸掉整个流程。`ToolRegistry.dispatch()` 和 `safe_read_file()` 都是这个模式的实例。

---

## 七、怎么判断自己学会了

能不看代码回答这十八个问题，就说明 ch01-13 全书过关了：

1. 一次 Agent 调用，消息列表里为什么会有 `role="tool"` 这种消息？谁写的？
2. 模型返回 `finish_reason="tool_calls"` 时，Loop 接下来做哪三步？
3. 为什么工具执行的异常要转成字符串，而不是直接抛给调用方？
4. 会话记忆里 `folded_count` 这个游标为什么必须存在？没有它会怎样？
5. Trimming 和 Summarization 分别在什么场景用？为什么说两者正交、可以组合？
6. 为什么 Clearing 要配 `exclude_tools` 和 `clear_at_least`？只看 `keep_recent` 会出什么问题？
7. 第 06 章的 MemorySession 和第 07 章的 Memory Tool 都是「记忆」，本质区别是什么？
8. MCP 的 Host / Client / Server 各是谁？为什么每个 server 要配一个专属 client？
9. 为什么 MCP 的工具列表要缓存、要分页、要命名空间？工具定义为什么不该全塞进上下文？
10. Skills 的三层渐进式披露分别是什么？为什么说技能可捆绑的上下文量「实际上是无界的」？
11. MCP 和 Skills 分别解决什么缺口？为什么技能脚本必须白名单 + 超时 + 防路径穿越？
12. spawn 和 fork 分别怎么建子窗口？为什么子代理的完整历史不能回传给主 Agent？
13. Harness 为什么用 JSON 功能清单而不是 Markdown？`finish()` 为什么要拒绝过早宣布胜利？
14. 「提交前必须扫描密钥」属于确定性还是非确定性规则？为什么不能只写进 CLAUDE.md？
15. Stop hook 的 exit 2 是怎么"不改 Loop 一行"就阻止 Agent 收尾的？为什么阻断要有上限？
16. 一次读 20 个 50KB 文件，PTCC 和 Tool Clearing 分别在哪一步起作用？为什么"事后删"比"一开始短"危害大？
17. 为什么评测报告必须带 `InfraConfig`？五组对照实验分别验证什么，怎样从表里读出"该不该默认开启"？
18. 全书方法论一句话是什么？反模式体检器为什么对三条反模式标 SKIP 而不是硬查？

前两题的答案在 `kernel/protocol.py` + `kernel/loop.py` 里；第 3 题在 `kernel/tool.py` 的 `ToolRegistry.dispatch()` 和 `safe_read_file()` 里有完整实现——错误变成 `ok=false` 的结构化观察，模型读得懂、能自愈。第 4、5 题在 `kernel/memory.py` 和教案 6.4 / 6.5 里。第 6 题在 `kernel/policy.py` 的 `clear_with_policy()` 与教案 7.3.5；第 7 题的答案一句话：**前者是框架自动折叠摘要，后者把读写决策交给模型自己**——教案 7.4.2 的结构化笔记。第 8、9 题在 `kernel/mcp.py` 与教案 8.2.2 / 8.2.4 / 8.2.7：一个 client 专属一个 server 才能隔离能力与缓存；工具清单属于 prompt 前缀，全量枚举既费 token 又毁缓存，所以按需加载 + 前缀隔离。第 10、11 题在 `kernel/skills.py` 与教案 9.1.2 / 9.1.3 / 8.3：元数据常驻、正文按任务加载、捆绑文件按需读取，正文与文件不必进窗口所以「实际上无界」；MCP 解决「够不着」、Skills 解决「不会做」，脚本是不可信输入的边界，必须白名单 + 防穿越 + 超时。第 12、13 题在 `kernel/subagent.py` 与教案 10.1 / 10.2：spawn 是全新 `[system, user]` 窗口、fork 把父快照当静态前缀，两者的 history 都是局部变量、返回只剩摘要——这是上下文隔离的核心；Harness 用 JSON 是因为模型更不容易重写它，且只暴露 `mark_passed()` 把写权限锁在 passes 字段，`finish()` 拒绝过早宣布胜利则对应教案 10.2.2 的 premature victory 失败模式。第 14、15 题在 `kernel/guardrails.py` 与教案 11.2 / 11.4 / 11.10：扫描密钥是「零例外」规则，必须放确定性层（hook + `onFailure: block`），写进 CLAUDE.md 只是让模型"尽量记得"，它会忘、会绕；Stop hook 的 exit 2 由 `StopHookModel.chat()` 翻译成一次 `stop_check` 工具调用，Loop 照常 dispatch 把 stderr 当观察回填，模型看到原因就继续干活——Loop 的三个不变量一个没破；阻断上限（教案的 8 次）防止检查永远不过时 Agent 无限重试烧钱，到顶就放行本轮但保留原因。第 16、17 题在 `kernel/performance.py` 和 `kernel/evaluation.py`：PTCC 在工具 handler 里就把完整输出挡在窗口外（模型只收摘要），Clearing 是结果已经进历史后再按策略清掉旧工具结果——事后删意味着模型已经读过噪声、推理链已形成，还容易破坏前缀缓存；评测五组是 A 基线 / B 仅缓存 / C +Clearing / D +Compaction / E 全开，逐组对比"成功率 / 成本 / 延迟"，纯赚的（成功率不变、成本降）才默认开启；`InfraConfig` 冻结 CPU/内存/超时/并发，因为 Agentic 评测的资源配置本身会影响跑分，不冻结就没法判断差异来自模型还是环境。第 18 题在 `kernel/frontier.py`：一句话方法论是"让模型眼之所见永远是最小的高信号窗口；让不可变的安全与质量边界永远由搭架强制执行，而不是靠模型记得"；三条反模式（编辑压缩产物、事后删历史、评测用丢推理框架）没有可靠的文件级机械探针——靠扫文件判不出运行时有没有改写压缩产物，硬查只会给出假阳性，所以如实标 SKIP 交人工审查，这正是"不假装自动化"的诚实设计。
