# py-agent-lab

> 面向 Java 背景开发者的 **Python + AI Agent 渐进式学习工程**：以 `toyharness` 的 13 章为教案，先手写零框架 Agent 内核（协议 / Loop / 工具 / 上下文）掌握运行原理，再用 pydantic、OpenAI SDK 等框架实现同一件事，理解生态在替你解决什么问题。Mock 模式无需 API Key 即可跑。

不从 LangChain 之类的框架入门——框架是壳，协议和 Loop 才是地基。

**当前进度：第 01 章 · 对接 LLM**。只保留这一章的代码，学完一章加一章。

---

## 快速开始（不需要 API Key）

```bash
cd py-agent-lab
make init          # uv sync：建虚拟环境 + 装依赖（等价于 Maven 首次拉包）
make run           # 跑内置演示，Mock 模式
uv run python -m agentlab "你好"   # 单次提问
make test          # pytest 验收
```

演示会打印一次完整的 chat 调用：请求 `messages` 长什么样、响应 `ChatResponse` 长什么样。这是所有 Agent 的地基。

接真实模型：在项目根目录建 `.env`（可参考 `.env.example`），写 `AGENT_API_KEY=sk-xxx`、`AGENT_BASE_URL=...`、`AGENT_MODEL_NAME=...`，留空则自动用 Mock。任何 OpenAI 兼容服务均可。

---

## 目录结构（当前 = 第 01 章）

```
py-agent-lab/
├── pyproject.toml              # 依赖与工具配置（≈ pom.xml）
├── Makefile                    # 常用命令速查（init/run/ask/test/lint/fmt）
├── LEARNING_GUIDE.md           # ★ 学习总纲：Java→Python 映射 + 13 章路线 + 避坑
├── lessons/README.md           # 章节练习索引
├── src/agentlab/
│   ├── kernel/                 # 【主线】手写内核，零框架
│   │   ├── protocol.py         #   消息 / 工具调用 / 响应协议三件套
│   │   └── model.py            #   模型抽象 + Mock + 手写 OpenAI 客户端
│   ├── framework/              # 【对照】同一概念的框架实现
│   │   ├── pydantic_model.py   #   pydantic 重写协议层
│   │   └── openai_sdk_model.py #   官方 SDK 替换手写 HTTP
│   ├── config.py               # pydantic-settings 配置（≈ @ConfigurationProperties）
│   ├── demo.py                 # 可运行演示
│   └── __main__.py             # CLI 入口
└── tests/test_ch01.py          # pytest 验收（≈ JUnit）
```

---

## 两层结构的设计理由

| 层 | 学什么 | 什么时候看 |
|---|---|---|
| `kernel/` 手写内核 | Python 语言本身 + Agent 运行原理 | **主线**，从第一天开始 |
| `framework/` 框架对照 | Python 生态在解决什么痛点 | 对应章节手写完成后，再来看 |

`kernel/` 刻意只用标准库（除了 `httpx` 发 HTTP），因为 toyharness 的核心结论就是：**表现最好的 Agent 实现没有复杂框架，只有可组合的简单模式**。你手写过一遍协议，再看任何 SDK 都会觉得"不过如此"。

后续章节按教案节奏往 `kernel/` 里加文件：`loop.py`(ch02)、`prompt.py`(ch03)、`tool.py`(ch04)、`context.py`(ch05-07)、`memory.py`(ch06)、`mcp.py`(ch08)、`skills.py`(ch09)、`subagent.py`(ch10)、`guardrails.py`(ch11)、`server/`(ch12)。

---

## 和 toyharness 的关系

- `toyharness` 是 **Java 教案**：`docs/md/` 13 章 + 32 个 Java 类。
- `py-agent-lab` 是 **Python 练习册**：同一套概念，用 Python 重写一遍，重点补齐 Python 语言与生态。
- 每章的正确学法：**读 toyharness 章节 → 看这里对应的 Python 代码 → 改代码 → 跑测试**。

详细路线见 `LEARNING_GUIDE.md`。
