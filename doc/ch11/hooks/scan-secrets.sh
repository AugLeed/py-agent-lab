#!/usr/bin/env bash
# 提交前扫描密钥的强制 hook（教案 11.10.2 的样例，改成 Python 项目场景）
# 由 settings.json 里 PreToolUse(Bash:git commit*) 调用：
#   exit 0 = 放行；exit 2 = 阻断并把下面 stderr 的原因告诉 Agent
#
# 教学要点：这是「零例外」规则，所以必须放在确定性层（hook），
# 不能只写进 CLAUDE.md 指望模型「记得」——模型会忘、会判断错、会找到例外。
# 配套 onFailure: block：连这个脚本本身崩了/超时也要挡住提交，不放过未扫描的代码。
if git diff --cached | grep -Eiq '(AKIA[0-9A-Z]{16}|-----BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY-----|sk-[A-Za-z0-9]{20,})'; then
  echo "检测到疑似密钥，禁止提交。请移出暂存区或改用密钥管理服务。" 1>&2
  exit 2
fi
exit 0
