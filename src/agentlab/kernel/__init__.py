"""手写内核层：零框架，对照 toyharness 的 Java 实现逐章重写。

- protocol.py  第 01 章  消息 / 工具调用 / 响应协议
- model.py     第 01 章  模型抽象 + Mock + 手写 OpenAI 客户端
- prompt.py    第 03 章  System Prompt
- tool.py      第 04 章  工具定义与注册中心
- loop.py      第 02 章  最小 Agent Loop（全书落点）

后续章节待实现：context.py(05-07) / mcp.py(08) / skills.py(09) /
subagent.py(10) / guardrails.py(11) / server(12)
"""
