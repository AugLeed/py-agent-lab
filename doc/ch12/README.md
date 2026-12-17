# doc/ch12 · 性能部署与评测样例

第十二章演示读写的真实文件都放在这里（不用临时目录，跑完就能打开看）。

| 文件 | 用途 | 说明 |
|---|---|---|
| `report-sample.log` | PTCC 演示的输入 | 9000+ 字符的大日志；`read_report` 工具只把头部+统计交给模型，完整正文不进上下文 |
| `eval_cases.json` | 评测集 | 用例含 expects/forbids 断言；生产环境要覆盖正常、边界、失败恢复 |
| `audit_report.json` | 演示生成 | `Meter.report()` 的缓存/成本/prefix_mismatch 审计结果，每次运行覆盖 |
| `eval_report.json` | 演示生成 | 五组对照实验的可 diff 报告：冻结基础设施 + 各变体指标 |

## 读报告的顺序

1. 先看 `audit_report.json` 的 `prefix_mismatch`：必须为 0，否则先修「谁改写了早期历史」。
2. 再看 `hit_rate`：过低说明静态前缀/工具顺序不稳；多轮长任务通常应 >0.5。
3. 最后看 `eval_report.json` 的五组行：成功率不变但成本更低的组可以默认开启；
   成功率更高但更贵的组按业务价值取舍，别默认「全开」。

## 基础设施噪音

`eval_report.json` 里的 `infra` 字段是冻结的 CPU / 内存 / 超时 / 并发 / 镜像配置。
同一模型在不同资源配置下 Agentic 评测可能差好几个百分点——跨模型对比前
先跑空载对照（`evaluation.compare_infra()`），确认环境稳定再下结论。
