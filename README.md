# py-agent-lab

> 面向 Java 背景开发者的 **Python + AI Agent 渐进式学习工程**：先手写零框架 Agent 内核（协议 / Loop / 工具 / 上下文）掌握运行原理，再用 pydantic、OpenAI SDK 等框架实现同一件事，理解生态在替你解决什么问题。Mock 模式无需 API Key 即可跑。

不从 LangChain 之类的框架入门——框架是壳，协议和 Loop 才是地基。

**当前进度：第 01–13 章（全书完）**（对接 LLM + 最小 Agent Loop + 提示词层 + 工具层 + 上下文设计 + 会话记忆 + 三原语整合 + MCP + Skills + 子代理与 Harness + 工程与确定性约束 + 性能部署与评测 + 前沿收束）。按教案节奏，学完一章加一章。

---

## 快速开始

```bash
cd py-agent-lab
make init          # uv sync：建虚拟环境 + 装依赖（等价于 Maven 首次拉包）
make run           # 跑内置演示，Mock 模式
uv run python -m agentlab "你好"   # 单次提问
make test          # pytest 验收
```

演示会打印一次完整的 Agent Loop：system 提示词与示例排在历史最前 → 上下文层裁剪出视图 → 模型 decides → 工具执行 → 观察回填 → 再问模型，直到模型自己停下。每一步的 `finish_reason`、`tool_calls`、观察内容、上下文 token 变化都可见；末尾依次展示严格 schema、参数校验错误、文件读取截断、上下文五类构成与 Clearing、会话记忆的 Trimming/摘要/里程碑/落盘恢复，以及第七章的 profiling → 策略组合 → 压缩产物原样透传，六个自主记忆工具的调用与路径穿越防护；再展示第八章的 JSON-RPC 信封、MCP 三原语、真实 stdio 子进程往返、多 server 命名空间桥接与代码执行模式文件树，第九章 Skills 的三层渐进式披露（元数据目录 → 正文 → 捆绑文件/脚本）、确定性脚本执行、路径穿越防护与披露成本对比；再展示第十章的子代理隔离（spawn/fork 只回摘要）、并发与递归防护、委派工具，以及 Harness 跨窗口续作（功能清单 + 进度日志 + 拒绝过早宣布胜利）；最后展示第十一章的确定性约束——黄金法则分层、权限 deny 全模式生效、Pre/Post hooks、沙箱路径与网络边界、Stop 检查的真实 Loop 闭环（exit 2 → stderr 回填 → 模型继续）、七类护栏 + tripwire、无人值守五问，并把权限与 hook 配置落盘成 `doc/ch11/settings.json`；最后展示第十二章的模型路由与 effort 配置、PTCC 把大日志挡在窗口之外、`Meter` 的缓存命中/成本/`prefix_mismatch` 审计、429/503 退避与 403 绝不重试，以及五组对照实验产出的可 diff 评测报告（冻结 CPU/内存/超时/并发配置）；最后展示第十三章的全书收束——七条架构共识映射到本项目模块、方法论一句话拆成三要素、六周进阶路线，以及把八条反模式变成扫真实文件的体检器（能自动查的 5 项机械检查、其余 3 项如实标 SKIP），体检报告落盘成 `doc/ch13/audit.json`。

演示读写的真实文件全部落在项目根的 `doc/` 目录（不用临时目录，跑完就能打开看），路径用 `__file__` 定位、与当前目录无关；会写文件的演示（ch06 / ch07 / ch10 / ch11）每次先重置到已知状态，ch12 的审计报告与评测报告、ch13 的体检报告每次覆盖写，反复运行输出一致。

接真实模型：在项目根目录建 `.env`（可参考 `.env.example`），写 `AGENT_API_KEY=sk-xxx`、`AGENT_BASE_URL=...`、`AGENT_MODEL_NAME=...`，留空则自动用 Mock。任何 OpenAI 兼容服务均可。

---

## 目录结构（当前 = 第 01–13 章，全书完）

```
py-agent-lab/
├── pyproject.toml              # 依赖与工具配置（≈ pom.xml）
├── Makefile                    # 常用命令速查（init/run/ask/test/lint/fmt）
├── LEARNING_GUIDE.md           # ★ 学习总纲：Java→Python 映射 + 13 章路线 + 避坑
├── lessons/README.md           # 章节练习索引
├── doc/                        # ★ 演示数据：make run 读写的真实文件都在这里（见 doc/README.md）
│   ├── ch04/sample.txt         #   文件读取截断的样例
│   ├── ch06/session.json       #   会话记忆落盘（演示覆盖写，跑完留最新快照）
│   ├── ch07/memory/            #   自主记忆笔记（演示重置后写，跑完留最终态）
│   ├── ch09/skills/            #   两份预置技能包：pdf / weekly-report
│   ├── ch10/                   #   Harness 样例：feature_list.json / progress.txt / init.sh
│   ├── ch11/                   #   确定性约束：settings.json（演示覆盖写）/ hooks/scan-secrets.sh（只读）
│   ├── ch12/                   #   性能评测：大日志样例 / 评测集 / 审计报告 / 对照实验报告
│   └── ch13/                   #   前沿收束：体检报告 audit.json（演示覆盖写）/ README
├── src/agentlab/
│   ├── kernel/                 # 【主线】手写内核，零框架
│   │   ├── protocol.py         #   消息 / 工具调用 / 响应协议三件套
│   │   ├── model.py            #   模型抽象 + Mock + 手写 OpenAI 客户端
│   │   ├── loop.py             #   ★ 最小 Agent Loop（骨架）+ re-export 工具层
│   │   ├── prompt.py           #   ★ 提示词层：四段 system + few-shot，静态放前
│   │   ├── tool.py             #   ★ 工具层：严格 schema / 参数校验 / 错误自愈 / 边界处理
│   │   ├── context.py          #   ★ 上下文层：token 预算 / Clearing / Compaction / 前缀审计 / ContextProvider 协议
│   │   ├── memory.py           #   ★ 会话记忆层：Trimming / 摘要 Prompt / 模型摘要 / 里程碑 / JSON 持久化
│   │   ├── policy.py           #   ★ 三原语整合：profiling / ContextPolicy / 白名单 Clearing / 组合编排
│   │   ├── memory_tool.py      #   ★ 自主记忆：六文件操作 + 路径穿越防护 + 工具注册
│   │   ├── mcp.py              #   ★ MCP 协议栈：JSON-RPC / stdio / 三原语 / Host / 命名空间桥接
│   │   ├── skills.py           #   ★ 技能层：SKILL.md / 三层渐进式披露 / 捆绑脚本 / 路径防护
│   │   ├── subagent.py         #   ★ 子代理：spawn/fork 隔离 / 并发与递归防护 / 委派 / Harness
│   │   ├── guardrails.py       #   ★ 确定性约束：权限/Hooks/Sandbox/Stop 检查/七类护栏/无人值守五问
│   │   ├── performance.py      #   ★ 性能部署：模型路由/effort/PTCC/Meter 审计/退避与 403
│   │   ├── evaluation.py       #   ★ 评测体系：断言与 LLM 裁判/五组对照/冻结基础设施/读表决策
│   │   └── frontier.py         #   ★ 前沿收束：七条共识/方法论/六周路线/反模式体检/全书收束
│   ├── framework/              # 【对照】同一概念的框架实现
│   │   ├── pydantic_model.py   #   pydantic 重写协议层
│   │   └── openai_sdk_model.py #   官方 SDK 替换手写 HTTP
│   ├── config.py               # pydantic-settings 配置（≈ @ConfigurationProperties）
│   ├── demo.py                 # 可运行演示
│   └── __main__.py             # CLI 入口
├── tests/test_ch01.py          # 第 01 章验收（≈ JUnit）
├── tests/test_ch02.py          # 第 02 章验收（三个不变量 + 事件日志）
├── tests/test_ch03.py          # 第 03 章验收（四段结构 + 静态放前 + Loop 接入）
├── tests/test_ch04.py          # 第 04 章验收（严格 schema + 校验自愈 + 边界处理）
├── tests/test_ch05.py          # 第 05 章验收（token 统计 + Clearing + Compaction + 前缀审计）
├── tests/test_ch06.py          # 第 06 章验收（Trimming + 摘要 Prompt/模型 + 折叠 + 里程碑 + 持久化）
├── tests/test_ch07.py          # 第 07 章验收（profiling + 策略/白名单 + 组合透传 + Memory 六操作 + 安全）
├── tests/test_ch08.py          # 第 08 章验收（JSON-RPC + 三原语 + 缓存/分页 + 命名空间 + stdio 往返）
├── tests/test_ch09.py          # 第 09 章验收（frontmatter + 三层披露 + 脚本确定性 + 路径防护 + Loop 接入）
├── tests/test_ch10.py          # 第 10 章验收（spawn/fork 隔离 + 并发/递归防护 + 委派 + Harness）
├── tests/test_ch11.py          # 第 11 章验收（权限/Hooks/Sandbox/Stop 检查/七类护栏/五问/配置）
├── tests/test_ch12.py          # 第 12 章验收（路由/PTCC/缓存成本审计/重试/对照评测）
└── tests/test_ch13.py          # 第 13 章验收（共识/方法论/路线/反模式体检/收束）
```

---

## 两层结构的设计理由

| 层 | 学什么 | 什么时候看 |
|---|---|---|
| `kernel/` 手写内核 | Python 语言本身 + Agent 运行原理 | **主线**，从第一天开始 |
| `framework/` 框架对照 | Python 生态在解决什么痛点 | 对应章节手写完成后，再来看 |

`kernel/` 刻意只用标准库（除了 `httpx` 发 HTTP），因为 toyharness 的核心结论就是：**表现最好的 Agent 实现没有复杂框架，只有可组合的简单模式**。你手写过一遍协议，再看任何 SDK 都会觉得"不过如此"。

全书 13 章已全部落地：ch13 是收束章，不引入新能力层，`kernel/` 不再增加新模块。
Loop 从第 02 章写成至今一行未改——所有能力都是可注入的协议实现或装饰器。

---

详细路线见 `LEARNING_GUIDE.md`。

---

## 开源协议

MIT License — 可自由使用、修改、分发、商用，只需保留版权声明。详见 [LICENSE](LICENSE)。
