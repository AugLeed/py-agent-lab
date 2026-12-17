# 章节练习索引

> 每完成一章，把状态改成 `[x]`，并在笔记栏写一句你自己总结的话。
> 教案在 `../toyharness/docs/md/`，Python 代码在 `../src/agentlab/`。
> **当前仓库保留第 01–13 章的代码（全书完）**；学到哪一章，就把那一章的代码加回来。

| 章 | 练习任务 | 状态 | 我的笔记 |
|---|---|---|---|
| 01 对接 LLM | 手写 Message/ToolCall/ChatResponse；对比 pydantic 版；切换真模型 | [x] | 已实现 kernel/protocol.py + model.py |
| 02 最小 Agent Loop | 给 Loop 加一个 `on_event` 日志；说出三个不变量 | [x] | 已实现 kernel/loop.py + test_ch02.py |
| 03 提示词层 | 改 `default_prompt()` 的四段内容；把 `tool_use_example_prompt()` 注入 Loop 观察行为 | [x] | 已实现 kernel/prompt.py + test_ch03.py |
| 04 工具层 | 给 `build_file_registry()` 加一个带 enum 参数的工具；给 `calculator` 加一个新校验 | [x] | 已实现 kernel/tool.py（strict schema + 校验 + 自愈）+ test_ch04.py |
| 05 上下文设计 | 调 `ContextWindow(keep_recent=1)` 看 token 变化；给 `audit_prefix` 加一种新变换 | [x] | 已实现 kernel/context.py（五类统计 + Clearing + Compaction 骨架 + 前缀审计 + ContextProvider）+ test_ch05.py |
| 06 会话记忆 | 调 `trim(max_turns=2)` 看整轮保留；给 Session 换 LlmSummarizer；验证 JSON 往返 | [x] | 已实现 kernel/memory.py（Trimming + 摘要 Prompt + 模型摘要 + 折叠 + 里程碑 + 持久化）+ test_ch06.py |
| 07 上下文管理三原语 | 调 `ContextStats.recommend()` 看 profiling 建议；给 `ContextPolicy.research()` 加一个 `exclude_tools`；给 MemoryStore 换一个非文件后端 | [x] | 已实现 kernel/policy.py（profiling + 策略预设 + 白名单 Clearing + 组合编排）+ kernel/memory_tool.py（六操作 + 路径穿越防护）+ test_ch07.py |
| 08 MCP | 给 weather server 加一个工具；用 `McpHost(enabled=("weather",))` 观察渐进式发现；把 `build_code_api_index()` 接到一个真实文件树 | [x] | 已实现 kernel/mcp.py（JSON-RPC + stdio/进程内传输 + 三原语 + Host/Client + 命名空间桥接 + 代码 API 索引）+ test_ch08.py |
| 09 Skills | 给 pdf 技能加一个捆绑脚本；调 `status()` 看披露节省；验证 `../../etc/passwd` 被挡下 | [x] | 已实现 kernel/skills.py（frontmatter + 三层披露 + 确定性脚本 + 路径防护 + 工具注册）+ test_ch09.py |
| 10 子代理与多智能体 | 调 `SubagentRunner.spawn/fork` 看主窗口只收摘要；把 `max_concurrent` 调到 1 对比；给委派工具加一个子代理；跑 Harness 的 onboard → finish 流程 | [ ] | 已实现 kernel/subagent.py（spawn/fork 隔离 + 只回摘要 + 并发/递归防护 + 委派工具 + Harness 功能清单/进度日志）+ test_ch10.py |
| 11 工程与确定性约束 | 改 `PermissionPolicy` 的 deny 列表看 .env 被挡；给 `HookRegistry` 加一条 PostToolUse 改写观察；把 `StopGate.block_cap` 调到 1 看防死循环；跑 UnattendedPlan.preflight() 看五问体检 | [ ] | 已实现 kernel/guardrails.py（权限 allow/ask/deny + Hooks + Sandbox + Stop 检查 + 七类护栏 + 无人值守五问 + settings 渲染）+ test_ch11.py |
| 12 性能部署与评测 | 改 `ModelRouter` 规则看路由变化；把 `build_ptcc_registry` 的 `head_chars` 调到 100 看摘要大小；给 `Meter.absorb()` 喂带 `prefix_mismatch` 的 usage 看审计失败；跑五组对照报告并改 `InfraConfig.cpu` 看 `compare_infra()` 报环境不可比 | [ ] | 已实现 kernel/performance.py（路由/effort/PTCC/Meter/MeteringModel/退避与 403）+ kernel/evaluation.py（判定器/五组对照/冻结基础设施/读表决策）+ test_ch12.py |
| 13 前沿展望 | 给 `audit_project()` 加一条你自己的反模式探针（如检测硬编码的 API key）；改 `CONSENSUS` 加一条你观察到的共识；把 `CLAUDE.md` 写到 201 行看体检器报 VIOLATION | [ ] | 已实现 kernel/frontier.py（七条共识/方法论拆解/六周路线/八类反模式 + 扫文件体检器/全书收束）+ test_ch13.py |

---

## 每章的通用动作

```bash
# 1. 读教案：../toyharness/docs/md/0N-xxx.md
# 2. 看代码：../src/agentlab/kernel/xxx.py（只保留已学到的章节）
# 3. 改代码，跑测试
cd .. && make test
# 4. 回到这里打勾、写笔记
```

不要跳过写笔记这一步。用 Java 的思维写一句"这相当于我以前写的 XXX"，记忆会牢很多。
