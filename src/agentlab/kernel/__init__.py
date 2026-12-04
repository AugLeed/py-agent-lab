"""手写内核层：第 01–05 章。

- protocol.py  消息 / 工具调用 / 响应协议三件套
- model.py     模型抽象 + MockChatModel + 手写 OpenAI 客户端
- loop.py      最小 Agent Loop：观察回填 / 事件日志 / 步数保险丝（工具层 re-export）
- prompt.py    提示词层：四段 system prompt + few-shot，静态放前动态放后
- tool.py      工具层：严格 schema / 参数校验 / 错误自愈 / 边界处理 / 命名空间
- context.py   上下文层：token 预算 / Clearing / Compaction 骨架 / 前缀审计 / 缓存切分

这一层的目标：看懂一次 chat 调用的协议、模型如何在循环里调工具，
如何用 system 提示词给 Loop 定行为边界、如何把工具从"能调"做到"调得好"，
以及如何把有限的上下文预算花在信号密度最高的 token 上。

第 06 章（Memory）与第 07 章（上下文三原语）学到时，再往 context.py 里补。
"""
