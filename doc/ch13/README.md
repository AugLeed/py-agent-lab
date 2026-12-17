# 第 13 章 · 前沿展望（全书收束）

这一章不引入新能力层，Loop 一行不改。它把前十二章串起来，回答四个问题：

| 小节 | 内容 | 项目里的落地 |
|---|---|---|
| 13.1 | 两家的七条架构共识 | `kernel/frontier.py` 的 `CONSENSUS` / `consensus_table()` |
| 13.2 | 方法论一句话 | `METHODOLOGY_ONE_LINER` / `methodology_breakdown()` |
| 13.3 | 六周进阶路线 | `SIX_WEEKS` / `roadmap_table()` |
| 13.4 | 八类反模式避坑 | `ANTI_PATTERNS` / `audit_project()` |
| 13.5 | 全书收束 | `final_summary()` |

## 文件说明

- `audit.json` — `make run` 时由 `audit_project(PROJECT_ROOT)` 生成的体检报告。
  五条反模式有机械探针（CLAUDE.md 行数、评测基线、模型路由、确定性约束、无人值守刹车），
  三条只能人工审查（如实标 `auto_checked: false`，不假装自动化）。
  报告内容确定、无时间戳，可进版本库做 diff。

## 自己跑一遍

```bash
make run          # 看第十三章演示段：共识表 / 方法论 / 六周路线 / 体检报告
make test         # tests/test_ch13.py：32 项验收
```

体检器的设计意图（对应教案 13.5）：

> 反模式不能只写在文档里让人「记住」——那正是全书反对的做法。
> 所以把它变成扫文件的机械检查，交给不会遗忘的框架层。
