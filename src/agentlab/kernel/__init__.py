"""手写内核层：第 01–13 章（全书完）。

- protocol.py  消息 / 工具调用 / 响应协议三件套
- model.py     模型抽象 + MockChatModel + 手写 OpenAI 客户端
- loop.py      最小 Agent Loop：观察回填 / 事件日志 / 步数保险丝（工具层 re-export）
- prompt.py    提示词层：四段 system prompt + few-shot，静态放前动态放后
- tool.py      工具层：严格 schema / 参数校验 / 错误自愈 / 边界处理 / 命名空间
- context.py   上下文层：token 预算 / Clearing / Compaction 骨架 / 前缀审计 / ContextProvider 协议
- memory.py    会话记忆层：Trimming / 摘要 Prompt / 模型摘要 / 滑窗折叠 / 里程碑 / JSON 持久化
- policy.py    三原语整合：profiling / ContextPolicy / 白名单 Clearing / 组合编排 / 压缩透传铁律
- memory_tool.py 自主记忆：MemoryStore 协议 / 六文件操作 / 路径穿越防护 / 工具注册
- mcp.py      MCP 协议栈：JSON-RPC 2.0 / stdio+进程内传输 / Host-Client-Server /
             Tools-Resources-Prompts / Elicitation / 缓存与分页 / 命名空间桥接 / 代码 API 索引
- skills.py   技能层：SKILL.md frontmatter / 三层渐进式披露 / 捆绑文件与确定性脚本 /
             路径穿越防护 / 注册进 ToolRegistry
- subagent.py 子代理：spawn/fork 上下文隔离 / 只回摘要 / 递归与并发上限 /
             委派工具 / Harness 跨窗口续作（功能清单 + 进度日志）
- guardrails.py 确定性约束：权限 allow/ask/deny（deny 全模式生效）/ Hooks 前后置 +
             onFailure block / Sandbox 路径与网络边界 / Stop 检查（exit 2 + 上限）/
             七类分层护栏 + tripwire / 无人值守五问与刹车 / settings.json 渲染
- performance.py 性能部署：模型路由 / effort 与 configuration_update / PTCC 大结果源头挡出窗口 /
             Meter 缓存+成本+prefix_mismatch 审计 / MeteringModel 装饰器 / 429/503 退避与 403 不重试
- evaluation.py  评测体系：EvalCase / 断言与 LLM 裁判 / 五组对照实验 /
             InfraConfig 冻结环境 / EvalRunner 可 diff 报告 / 读表决策规则
- frontier.py   前沿收束（不引入新能力层）：七条架构共识映射 / 方法论一句话拆解 /
             六周进阶路线 / 八类反模式 + 扫真实文件的体检器 / 全书收束

这一层的目标：看懂一次 chat 调用的协议、模型如何在循环里调工具，
如何用 system 提示词给 Loop 定行为边界、如何把工具从"能调"做到"调得好"，
如何把有限的上下文预算花在信号密度最高的 token 上，
如何让 Agent 在长会话里既记得住、又不被历史淹没，
如何按 profiling 结果组合三原语、让模型自主读写结构化笔记，
如何用 MCP 把外部工具标准化接入、用 Skills 把程序性知识按需注入，
以及如何把独立工作隔离进子窗口、靠文件状态跨窗口续作，
以及如何把「必须/绝不」的规则从模型大脑搬进框架强制层（护栏不是提示词），
以及如何先建立可复现基线、再按数据调配置（性能与评测），
以及如何把全书的共识、路线与避坑清单固化成可自检的静态知识（前沿收束）——
协议分层、知识分层、上下文分层、安全分层、度量分层、收束分层，Loop 一行不改。
"""
