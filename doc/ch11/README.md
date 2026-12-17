# doc/ch11/ —— 第 11 章演示数据

`make run` 的第 11 章段会读写这里的真实文件（见根 `doc/README.md` 的两个约定）。

| 路径 | 章节 | 用途 | 谁写 |
| --- | --- | --- | --- |
| `settings.json` | 11 工程与确定性约束 | 权限规则 + Stop/Pre/Post hooks 的确定性配置 | 演示**覆盖写**（内容固定，可反复跑） |
| `hooks/scan-secrets.sh` | 11 工程与确定性约束 | 提交前扫描密钥的强制 hook 样例（exit 2 阻断） | 预置样例，只读 |

## 为什么这两个文件值得放在一起看

`settings.json` 是教案 11.10.1 的最小可用配置落到本项目后的样子：

- `permissions.deny` 里放 `.env` / `secrets/**` 的读取禁令——**deny 在所有权限模式下都生效**，
  所以即使 `bypassPermissions` 也拦得住；allow 里放测试命令，ask 里放 `git push`。
- `hooks.Stop` 的 `python -m pytest -q 1>&2 || exit 2` 就是「能运行的检查」：
  测试没过就阻断模型收尾，诊断写到 stderr 让模型知道为什么还不能结束。
  它和 `Makefile` 的 `make test`、CI 里跑的是同一份检查——本地先挡、CI 再兜底。
- `hooks.PreToolUse` 把 `scan-secrets.sh` 绑到 `git commit`：命中密钥即 exit 2。
  这个脚本带 `onFailure: block`，连自己崩了也挡住提交——零例外规则的正确落点。

打开 `settings.json` 对照 `src/agentlab/kernel/guardrails.py` 的 `AgentSettings.to_dict()`
看：配置文件就是代码里那几道确定性门禁的数据化表达。
