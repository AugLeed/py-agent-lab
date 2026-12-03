"""手写内核层：第 01–04 章。

- protocol.py  消息 / 工具调用 / 响应协议三件套
- model.py     模型抽象 + MockChatModel + 手写 OpenAI 客户端
- loop.py      最小 Agent Loop：观察回填 / 事件日志 / 步数保险丝（工具层 re-export）
- prompt.py    提示词层：四段 system prompt + few-shot，静态放前动态放后
- tool.py      工具层：严格 schema / 参数校验 / 错误自愈 / 边界处理 / 命名空间

这一层的目标：看懂一次 chat 调用的协议、模型如何在循环里调工具，
如何用 system 提示词给 Loop 定行为边界，以及如何把工具从"能调"做到"调得好"。
第 05 章（上下文）学到时再加进来。
"""
