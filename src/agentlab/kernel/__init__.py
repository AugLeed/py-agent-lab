"""手写内核层：第 01–02 章。

- protocol.py  消息 / 工具调用 / 响应协议三件套
- model.py     模型抽象 + MockChatModel + 手写 OpenAI 客户端
- loop.py      最小 Agent Loop：工具分派 / 观察回填 / 事件日志 / 步数保险丝

这一层的目标：看懂一次 chat 调用的请求与响应协议，以及模型如何在循环里调工具。
第 03 章（Prompt）、第 04 章（Tool）学到时再加进来。
"""
