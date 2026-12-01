"""手写内核层：第 01–03 章。

- protocol.py  消息 / 工具调用 / 响应协议三件套
- model.py     模型抽象 + MockChatModel + 手写 OpenAI 客户端
- loop.py      最小 Agent Loop：工具分派 / 观察回填 / 事件日志 / 步数保险丝
- prompt.py    提示词层：四段 system prompt + few-shot，静态放前动态放后

这一层的目标：看懂一次 chat 调用的协议、模型如何在循环里调工具，
以及如何用 system 提示词给 Loop 定行为边界。
第 04 章（Tool）学到时再加进来。
"""
