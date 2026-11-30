"""手写内核层：第 01 章 对接 LLM。

- protocol.py  消息 / 工具调用 / 响应协议三件套
- model.py     模型抽象 + MockChatModel + 手写 OpenAI 客户端

这一层的目标：看懂一次 chat 调用的请求与响应协议。
第 02 章（Agent Loop）、第 03 章（Prompt）、第 04 章（Tool）学到时再加进来。
"""
