# doc/ —— 演示数据目录

`make run`（第 01–13 章演示）用到的**真实文件**都放在这里。

以前演示用 `tempfile.TemporaryDirectory()`：文件在进程退出时就被删掉，跑完什么也看不到。
现在改成项目内的固定路径——每次演示都读写下面这些文件，你可以随时打开看、动手改、再跑一遍观察变化。

## 目录内容

| 路径 | 章节 | 用途 | 谁写 |
| --- | --- | --- | --- |
| `ch04/sample.txt` | 04 工具层 | `file_read` 读取 + 字符截断的对象 | 预置样例，只读 |
| `ch06/session.json` | 06 会话记忆 | `save_json()` / `load_json()` 落盘往返 | 演示**覆盖写**，跑完留最新快照 |
| `ch07/memory/` | 07 自主记忆 | `memory_create` / `str_replace` / `view` 的操作对象 | 演示先重置再写，跑完留最终态 |
| `ch09/skills/` | 09 Skills | 三层渐进式披露的示例技能包 | 预置样例，只读 |
| `ch10/` | 10 Harness | 功能清单 + 进度日志 + 启动脚本 | 演示先重置再写，跑完留最终态；`init.sh` 只读 |
| `ch11/` | 11 确定性约束 | `settings.json`（权限 + hooks）/ `hooks/scan-secrets.sh` | `settings.json` 演示覆盖写（内容固定）；hook 脚本只读 |
| `ch12/` | 12 性能部署与评测 | PTCC 大日志 / 评测集 / 审计与对照实验报告 | `report-sample.log`、`eval_cases.json` 只读；两份报告演示覆盖写（内容固定） |
| `ch13/` | 13 前沿展望 | 反模式体检报告 `audit.json` | `audit.json` 演示覆盖写（内容固定、无时间戳，可 diff）；`README.md` 只读 |

## 两个约定

1. **路径用 `__file__` 定位，不依赖当前目录**：`demo.py` 里 `PROJECT_ROOT = Path(__file__).resolve().parents[2]`，
   所以 `make run` 或 `python -m agentlab` 从任意目录启动都能找到这里。
2. **会写文件的演示是幂等的**：ch06 / ch07 / ch10 / ch11 每次跑之前先把演示文件重置到已知状态；
   ch12 的报告每次覆盖写固定内容（无时间戳），因此反复运行输出一致，
   不会因"文件已存在"而失败，报告也能直接进版本库做 diff。

> 测试（`tests/`）仍然用临时目录——那是测试隔离的要求，与演示文件无关。
