"""第 11 章 · 工程与确定性约束 —— 把「必须 / 绝不」搬出模型的大脑。

教案 11.2 的全书级框架：
    允许合理例外的规则 → 非确定性层（prompt / CLAUDE.md / skills），由模型判断；
    每次都必须 / 绝不能发生的规则 → 确定性层（hooks / deny / sandbox / 测试 / CI），
    由框架强制执行，不依赖模型「记得」。

本章把确定性层落成五块可运行的代码，并且**一行不改 AgentLoop**：

1. PermissionPolicy  —— allow / ask / deny 三桶规则；deny 在所有模式下都生效（11.4.2）。
2. HookRegistry      —— PreToolUse / PostToolUse 固定点插你的代码；
                        onFailure=block 表示 hook 崩溃也阻断（11.4.1）。
3. Sandbox           —— 路径与网络的软沙箱：deny 优先、工作区边界、只读目录（11.4.3）。
4. StopGate          —— 能运行的检查：exit 2 阻断停止，stderr 当
                        「还不能结束的原因」喂回去（11.3.1）；到上限就放行，防死循环。
5. GuardrailPipeline —— 教案 11.4.4 的七类分层护栏 + tripwire 中断。

外加两个「无人值守」工具：UnattendedPlan（11.7 五问）与 AgentSettings（11.10 配置渲染）。

Java 类比：这一层就是 Spring Security 的 FilterChain + HandlerInterceptor + @ControllerAdvice
+ CI 门禁的组合——请求（工具调用）在进 Controller（handler）之前先过一串拦截器，
任何一环 reject 都返回结构化错误，而不是让业务代码自己「自觉」。

设计铁律：护栏的失败是「观察」不是「异常」。和 ToolRegistry.dispatch() 一样，
被拦下的动作返回 {"ok": false, "error": ...}，模型读得懂、能改、能自愈；
框架层面则留下 audit 记录，满足教案 11.0「约束体系必须可审计」。
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentlab.kernel.context import ContextProvider
from agentlab.kernel.loop import AgentLoop, EventHook
from agentlab.kernel.model import ChatModel
from agentlab.kernel.prompt import PromptLayer
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall
from agentlab.kernel.tool import ToolRegistry, ToolSpec, error_result

# 类型别名：用 Literal 把「只有这几种取值」写进签名（Java 里你得先 enum）。
Decision = Literal["allow", "ask", "deny"]
PermissionMode = Literal["default", "acceptEdits", "plan", "dontAsk", "bypassPermissions"]
HookPoint = Literal["pre_tool_use", "post_tool_use"]
Risk = Literal["low", "medium", "high"]

# Stop hook 用来把「检查失败」伪装成一次工具调用的内部工具名（见 StopHookModel）。
STOP_CHECK_TOOL = "stop_check"


def rule_placement(allows_exceptions: bool) -> Literal["prompt", "framework"]:
    """黄金法则（教案 11.2）：一条规则该放在哪一层。

    参数：
        allows_exceptions: 这条规则是否允许「看情况」的合理例外
    返回：
        "prompt"    —— 非确定性层：写进 prompt / CLAUDE.md / skills，让模型结合上下文判断
        "framework" —— 确定性层：写进 hooks / deny / sandbox / 测试 / CI，框架强制执行

    为什么这个函数存在：它不是「工具」，而是把教案最重要的判断标准固化成一个
    可测试的决定。Java 里这类判断常散落在 if 里，这里给它一个名字，读代码时一眼可见。
    """
    return "prompt" if allows_exceptions else "framework"


# ---------------------------------------------------------------------------
# 1) 权限规则（教案 11.4.2）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PermissionRule:
    """一条权限规则：匹配的是**工具调用**，不是「意图」。

    字段：
        tool:     工具名，或 "*" 表示任意工具
        decision: allow / ask / deny
        argument: 可选的参数约束，写 "Bash(git push *)" 这种形式时是 "git push *"

    教案 11.4.2 的边界认知：deny Read 能拦 cat .env（ harness 识别常见读文件命令），
    但拦不住「脚本自己打开该文件」——所以安全相关要 deny + sandbox 双保险。
    本类只做前者，Sandbox 做后者。

    frozen=True ≈ Java record：规则是配置数据，不该被运行时改动。
    """

    tool: str
    decision: Decision
    argument: str | None = None

    @staticmethod
    def parse(text: str) -> PermissionRule:
        """把 "Bash(git push *)" / "Read" 这种配置文本解析成规则。

        参数：
            text: settings.json 里 allow/ask/deny 数组的一项
        返回：
            PermissionRule（decision 先占位 "allow"，由所属桶覆盖）

        为什么自己写解析而不引依赖：格式只有「名字」和「名字(参数)」两种，
        手写十几行比装一个解析库更适合教学；Java 里你大概会用正则 split。
        """
        text = text.strip()
        if text.endswith(")") and "(" in text:
            tool, rest = text.split("(", 1)
            return PermissionRule(tool.strip(), "allow", rest[:-1].strip())
        return PermissionRule(text, "allow")

    def matches(self, tool: str, arguments: dict[str, Any]) -> bool:
        """判断这条规则是否命中一次具体的工具调用。

        参数：
            tool:      工具名
            arguments: 模型给的参数字典
        返回：
            True / False

        参数约束用「通配转正则」实现：把 * 换成 .*，再 re.match（从头匹配）。
        Java 里等价做法是 Pattern.compile("^" + escaped.replace("*", ".*") + "$")。
        """
        if self.tool != "*" and self.tool != tool:
            return False
        if self.argument is None:
            return True
        pattern = "^" + re.escape(self.argument).replace(r"\*", ".*") + "$"
        # 一个规则可能约束命令，也可能约束文件路径；三者都拿来试，
        # 才同时覆盖 Bash(git push *) 与 Read(./secrets/**) 两种写法。
        candidates = (
            str(arguments.get(key, ""))
            for key in ("command", "path", "file_path")
        )
        return any(re.match(pattern, candidate) for candidate in candidates)


@dataclass
class PermissionPolicy:
    """allow / ask / deny 三个规则桶 + 当前权限模式。

    字段：
        mode: default / acceptEdits / plan / dontAsk / bypassPermissions

    判定顺序（顺序本身就是安全语义）：
        1. deny 先判，且**无视 mode** —— 教案 11.4.2 的关键事实：
           deny 在 auto 与 bypassPermissions 下照样生效，.env 禁令必须放这里。
        2. allow 放行。
        3. ask：dontAsk / bypassPermissions 模式下自动放行，其余要人工批准。
        4. 都没命中 = 默认拒绝（白名单思维），dontAsk 下直接 deny。

    Java 类比：一条 chain of responsibility，顺序固定，短 circuit 返回。
    """

    allow: tuple[PermissionRule, ...] = ()
    ask: tuple[PermissionRule, ...] = ()
    deny: tuple[PermissionRule, ...] = ()
    mode: PermissionMode = "default"

    @classmethod
    def from_lists(
        cls,
        *,
        allow: Sequence[str] = (),
        ask: Sequence[str] = (),
        deny: Sequence[str] = (),
        mode: PermissionMode = "default",
    ) -> PermissionPolicy:
        """按 settings.json 的字符串列表风格构造策略（教学友好的工厂方法）。

        参数：
            allow/ask/deny: 每项是 "工具名" 或 "工具名(参数通配)" 形式
            mode:           权限模式
        返回：
            PermissionPolicy

        为什么用 classmethod 而不是直接让调用方写 PermissionRule(...)：
        教案里的配置就是字符串数组，工厂方法让「代码」和「配置文件」长得一样。
        """

        def bucket(items: Sequence[str], decision: Decision) -> tuple[PermissionRule, ...]:
            """把一个字符串桶转成规则元组，decision 由桶决定而不是文本里写。"""
            rules: list[PermissionRule] = []
            for item in items:
                parsed = PermissionRule.parse(item)
                rules.append(PermissionRule(parsed.tool, decision, parsed.argument))
            return tuple(rules)

        return cls(allow=bucket(allow, "allow"), ask=bucket(ask, "ask"),
                   deny=bucket(deny, "deny"), mode=mode)

    def check(self, tool: str, arguments: dict[str, Any]) -> Decision:
        """对一次工具调用给出裁决。

        参数：
            tool:      工具名
            arguments: 参数字典
        返回：
            allow / ask / deny

        注意这里判断的是「工具调用」——模型说「我只是想看看配置」不算数，
        它真正发起 Read(path=.env) 才会被 deny 命中（教案 11.4.2）。
        """
        if any(rule.matches(tool, arguments) for rule in self.deny):
            return "deny"
        if any(rule.matches(tool, arguments) for rule in self.allow):
            return "allow"
        if any(rule.matches(tool, arguments) for rule in self.ask):
            return "allow" if self.mode in ("dontAsk", "bypassPermissions") else "ask"
        # 白名单思维：没写进 allow 的就是默认拒绝。dontAsk 下没人可问，只能拒。
        return "deny" if self.mode == "dontAsk" else "ask"


# ---------------------------------------------------------------------------
# 2) Hooks：在循环固定点运行你的代码（教案 11.4.1）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HookResult:
    """一个 hook 的裁决：blocked=True 等价于 shell hook 的 exit 2。

    字段：
        blocked: 是否阻断这次动作
        reason:  阻断原因——shell hook 写到 stderr 的内容会被 harness 转告模型
        data:    附加数据；PostToolUse 可以放 {"observation": ...} 来改写观察

    注意 frozen 是「浅冻结」：data 这个 dict 本身仍可变，别把它当常量共享。
    """

    blocked: bool = False
    reason: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, **data: Any) -> HookResult:
        """放行；data 可携带对观察的改写。"""
        return cls(blocked=False, data=data)

    @classmethod
    def block(cls, reason: str, **data: Any) -> HookResult:
        """阻断；reason 会变成模型看到的结构化错误里的 message。"""
        return cls(blocked=True, reason=reason, data=data)


# hook 处理器签名：收工具名 + 参数字典，返回裁决。≈ Java 的 BiFunction。
HookFn = Callable[[str, dict[str, Any]], HookResult]


@dataclass(frozen=True)
class Hook:
    """一个 hook = 固定时机 + 匹配器 + 你的代码 + 崩溃时的处置。

    字段：
        point:       pre_tool_use / post_tool_use
        matcher:     "*" 或 "Read|Write|Edit"（教案 settings.json 的 matcher 语法）
        handler:     你要跑的确定性代码
        on_failure:  "block"（失败也挡，fail-closed）/ "continue"（失败放行）
        description: 进审计日志的名字

    教案 11.4.1：「提交前扫描密钥」这类 hook 必须 onFailure=block——
    hook 自己崩了或超时也要阻止动作，宁可挡住也不能让未扫描的提交过去。
    """

    point: HookPoint
    matcher: str
    handler: HookFn
    on_failure: Literal["block", "continue"] = "block"
    description: str = ""

    def matches(self, tool: str) -> bool:
        """matcher 是否命中工具名；"*" 表示全部。"""
        if self.matcher == "*":
            return True
        return tool in [name.strip() for name in self.matcher.split("|")]


@dataclass
class HookRegistry:
    """hook 注册表 + 审计日志。

    字段：
        hooks: 按注册顺序执行
        audit: 每次运行的裁决都留痕——教案 11.0 的复盘指出「约束必须可审计」

    Java 类比：InterceptorRegistry + 一个内存 audit appender。
    """

    hooks: list[Hook] = field(default_factory=list)
    audit: list[dict[str, Any]] = field(default_factory=list)

    def register(self, hook: Hook) -> None:
        """注册一个 hook（同名允许重复，按注册顺序跑）。"""
        self.hooks.append(hook)

    def run(self, point: HookPoint, tool: str, arguments: dict[str, Any]) -> HookResult:
        """在固定时机跑所有匹配的 hook，第一个阻断即短路返回。

        参数：
            point:      pre_tool_use 或 post_tool_use
            tool:       当前工具名
            arguments:  当前参数（PostToolUse 会额外塞一个 observation 键）
        返回：
            第一个阻断结果，或全部放行

        关键语义：handler 抛异常时按 on_failure 处置。这与 ToolRegistry.dispatch()
        的「异常转观察」不同——那是保护模型自愈，这里是保护安全门禁不被绕过。
        """
        last: HookResult = HookResult.ok()
        for hook in self.hooks:
            if hook.point != point or not hook.matches(tool):
                continue
            try:
                result = hook.handler(tool, dict(arguments))
            except Exception as exc:  # noqa: BLE001 - 边界处兜住，按策略阻断或放行
                if hook.on_failure == "block":
                    result = HookResult.block(f"hook {hook.description} 执行失败：{exc}")
                else:
                    result = HookResult.ok(hook_error=str(exc))
            # 关键：保留最后一个 hook 的裁决——PostToolUse 会用 data["observation"]
            # 改写交给模型的观察。若在这里直接 return 一个新建的 ok()，改写会丢失。
            last = result
            self.audit.append({
                "point": point,
                "tool": tool,
                "hook": hook.description,
                "blocked": result.blocked,
                "reason": result.reason,
            })
            if result.blocked:
                return result
        return last

    def audit_log(self) -> list[dict[str, Any]]:
        """返回审计记录的副本，避免调用方直接改内部列表。"""
        return list(self.audit)


# ---------------------------------------------------------------------------
# 3) Sandbox：deny + 沙箱双保险（教案 11.4.3）
# ---------------------------------------------------------------------------

# 只写这些工具名片段算「写操作」；memory_create / file_write 都能命中。
_WRITE_HINTS = ("write", "edit", "create", "delete", "rename", "replace", "insert")
# 默认禁网；WebFetch deny 管不住 curl，除非开沙箱——这就是 Sandbox 存在的理由。
_NETWORK_HINTS = ("web_fetch", "web_search", "http", "curl", "fetch")


@dataclass(frozen=True)
class Sandbox:
    """OS 沙箱的教学版：把文件系统与网络边界写成确定性规则。

    字段：
        workspace:  允许写的工作区根目录
        read_only:  工作区内也不许写的关键目录（教案 Codex 的 .git / .codex）
        deny_read:  连读都不许的路径通配（.env / secrets/**）
        network:    是否允许联网，默认 False（默认禁网阻断外泄）
        strict:     True 表示关闭「沙箱外重试」——没有第二条路可绕

    为什么不用真 OS 沙箱：本项目是教学代码，目标是看懂边界的**语义**。
    生产环境请用 OS 级沙箱（macOS Seatbelt / Linux bubblewrap），
    并把 deny 规则同时写进 harness——教案强调的「纵深防御」。
    """

    workspace: Path
    read_only: tuple[str, ...] = (".git", ".codex")
    deny_read: tuple[str, ...] = (".env", ".env.local", "secrets/**")
    network: bool = False
    strict: bool = False

    @staticmethod
    def _norm_pattern(pattern: str) -> str:
        """把 "./secrets/**" 规范成 "secrets/**"，去掉容易误判的前导 ./。"""
        return pattern[2:] if pattern.startswith("./") else pattern

    def check(self, tool: str, arguments: dict[str, Any]) -> HookResult:
        """检查一次工具调用是否越界。

        参数：
            tool:      工具名
            arguments: 参数字典（路径可能藏在 path / file_path / target 里）
        返回：
            HookResult.ok() 或 HookResult.block(reason)

        判定顺序：路径穿越 → deny_read → 只读目录写入 → 网络。
        deny 优先于 allow 是教案 11.4.3 网络代理部分的明确要求，这里同样适用。
        """
        name = tool.lower()
        raw_path = next(
            (str(arguments[key]) for key in ("path", "file_path", "target") if key in arguments),
            None,
        )
        if raw_path is not None:
            candidate = Path(raw_path).expanduser()
            base = self.workspace.resolve()
            # 相对路径按工作区解释；绝对路径也照样校验，不能因为写了绝对路径就绕过。
            full = candidate if candidate.is_absolute() else base / candidate
            resolved = full.resolve()
            try:
                rel = resolved.relative_to(base).as_posix()
            except ValueError:
                return HookResult.block(f"沙箱越界：{raw_path} 不在工作区 {base} 内")
            # 1) 敏感文件：连读都不许（deny 优先）
            for pattern in self.deny_read:
                if re.match("^" + re.escape(self._norm_pattern(pattern)).replace(r"\*", ".*") + "$",
                            rel):
                    return HookResult.block(f"沙箱禁止访问敏感路径：{rel}（规则 {pattern}）")
            # 2) 只读目录：读可以，写不行
            is_write = any(hint in name for hint in _WRITE_HINTS)
            if is_write:
                for protected in self.read_only:
                    if rel == protected or rel.startswith(protected + "/"):
                        return HookResult.block(f"沙箱只读目录不可写：{rel}")
        # 3) 默认禁网：模型想用 fetch/curl 类工具时挡下
        if not self.network and any(hint in name for hint in _NETWORK_HINTS):
            return HookResult.block(f"沙箱默认禁网：工具 {tool} 需要显式开启 network")
        return HookResult.ok()


# ---------------------------------------------------------------------------
# 4) 能运行的检查：Stop hook（教案 11.3.1）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckResult:
    """一次「能运行的检查」的结果，故意模仿 shell 的 exit code 约定。

    字段：
        exit_code: 0 通过；2 阻断停止；其它非零按「检查失败」处理但本教学版只认 2
        stdout:    正常输出
        stderr:    **阻断原因**——harness 把它转告模型：「还不能结束，因为……」
                   （编译器的诊断信息写到 stderr 正是为此）

    Java 类比：一个带 code + message 的 Result 对象；区别是 code=2 有专门语义。
    """

    exit_code: int
    stdout: str = ""
    stderr: str = ""

    @property
    def blocked(self) -> bool:
        """exit code 2 = 阻断停止（教案 Stop hook 的硬约定）。"""
        return self.exit_code == 2

    @classmethod
    def passed(cls, stdout: str = "") -> CheckResult:
        """构造通过结果。"""
        return cls(exit_code=0, stdout=stdout)

    @classmethod
    def blocked_by(cls, reason: str) -> CheckResult:
        """构造阻断结果，reason 放进 stderr。"""
        return cls(exit_code=2, stderr=reason)


# 检查函数签名：收当前历史，返回检查结果。真实 harness 里这里是一条 shell 命令。
CheckFn = Callable[[list[Message]], CheckResult]


def command_check(argv: Sequence[str], *, timeout: float = 10.0) -> CheckFn:
    """把一条真实命令适配成 CheckFn（教案 11.3.1 的 command hook）。

    参数：
        argv:    命令与参数组成的列表，例如 [sys.executable, "-m", "pytest", "-q"]
        timeout: 超时秒数，防止检查本身挂死
    返回：
        CheckFn 闭包

    安全纪律：shell=False + argv 列表 → 没有 shell 注入面；argv 来自**配置**，
    绝不能拼模型输出。stdin 喂历史的 JSON 快照，让命令能据实判断（比如
    扫描助手有没有跑过测试）。Java 里就是 ProcessBuilder(list) 而不是 exec(String)。
    """
    def check(messages: list[Message]) -> CheckResult:
        snapshot = json.dumps(
            [{"role": m.role, "content": m.content} for m in messages],
            ensure_ascii=False,
        )
        proc = subprocess.run(  # noqa: S603 - argv 来自配置且 shell=False，是有意的
            list(argv),
            input=snapshot,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            check=False,
        )
        return CheckResult(proc.returncode, proc.stdout, proc.stderr)

    return check


@dataclass
class StopGate:
    """Stop hook：模型想停时强制跑检查，阻断原因喂回去，连续阻断有上限。

    字段：
        checks:    一条或多条检查，按顺序跑
        block_cap: 连续阻断上限（教案 11.3.1 的 8 次），防死循环
        blocks:    当前累计阻断数
        audit:     每次检查留痕

    教案细节：连续阻断达到上限时，harness 会「覆盖下一 block 并结束本轮」——
    本实现在 blocks >= block_cap 时把阻断降级为通过，但 reason 仍写进 stdout，
    既不烧钱也不静默丢信息。
    """

    checks: tuple[CheckFn, ...] = ()
    block_cap: int = 8
    blocks: int = 0
    audit: list[dict[str, Any]] = field(default_factory=list)

    def run(self, messages: list[Message]) -> CheckResult:
        """跑完所有检查；遇到第一个阻断就返回它。

        参数：
            messages: 当前历史（发给模型前的那份）
        返回：
            CheckResult

        注意：这里不改 messages——检查和上下文裁剪一样，只影响「视图 / 是否放行」，
        不破坏 Loop 的历史单向生长不变量。
        """
        for index, check in enumerate(self.checks):
            result = check(messages)
            if result.blocked:
                if self.blocks >= self.block_cap:
                    # 到顶：降级为放行，理由写进 stdout；必须立刻返回这个结果，
                    # 否则会掉到函数末尾的新 passed()，理由就丢了。
                    result = CheckResult.passed(
                        f"已达阻断上限 {self.block_cap}，放行本轮；原因：{result.stderr}"
                    )
                    self.audit.append({
                        "check": index, "exit_code": result.exit_code,
                        "blocked": False, "stderr": result.stdout,
                    })
                    return result
                self.blocks += 1
            self.audit.append({
                "check": index,
                "exit_code": result.exit_code,
                "blocked": result.blocked,
                "stderr": result.stderr,
            })
            if result.blocked:
                return result
        return CheckResult.passed()

    @property
    def exhausted(self) -> bool:
        """阻断次数是否已到上限（到顶后不再把模型往回踢）。"""
        return self.blocks >= self.block_cap


def build_stop_check_tool(name: str = STOP_CHECK_TOOL) -> ToolSpec:
    """造一个内部工具，把 Stop hook 的 stderr 变成 role="tool" 观察。

    参数：
        name: 工具名，默认 stop_check
    返回：
        ToolSpec

    为什么要有这个工具：AgentLoop 只在模型「不再请求工具」时收尾。
    想阻止它收尾，唯一的确定性办法是让它再走一轮工具往返——
    于是 harness 伪造一次对这个工具的调用，dispatch 结果就是「还不能结束」的原因。
    Loop 一行不改，却实现了 Stop hook 的阻断语义。
    """
    def handler(args: dict[str, Any]) -> str:
        """把 reason 包成结构化错误观察，模型读后知道要继续修而不是直接结束。"""
        return error_result(
            "stop_check_blocked",
            message="检查未通过，还不能结束",
            reason=str(args.get("reason", "")),
            hint="请根据 reason 修复后再次尝试结束；这是 Stop hook 的确定性阻断，不是模型自觉",
        )

    return ToolSpec(
        name=name,
        description=(
            "内部工具：Stop hook 阻断时由框架调用，把检查失败原因作为观察回填给模型。"
            "模型不要主动调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "检查失败原因（stderr）"},
            },
            "required": ["reason"],
        },
        handler=handler,
        strict=True,
    )


class StopHookModel(ChatModel):
    """模型装饰器：把「Stop hook 阻断」翻译成一次工具往返，Loop 保持无感。

    字段：
        inner:    被包装的真实模型 / Mock
        gate:     StopGate（能运行的检查）
        tool_name: 用于回填原因的内部工具名
        nudges:    本会话伪造了多少次工具调用（可观测）

    行为：
        1. 模型还在请求工具 → 原样返回， Stop 时机未到；
        2. 模型想收尾 → 先跑 gate；通过则放行它的最终回答；
        3. 检查 exit 2 → 返回一次 stop_check 工具调用（finish_reason="tool_calls"），
           Loop 照常 dispatch，stderr 成为模型下一轮看到的唯一新信息。

    Java 类比：Decorator 模式包住 ChatModel 接口；对 AgentLoop 而言完全透明。
    """

    def __init__(
        self, inner: ChatModel, gate: StopGate, *, tool_name: str = STOP_CHECK_TOOL
    ) -> None:
        self.inner = inner
        self.gate = gate
        self.tool_name = tool_name
        self.nudges = 0

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        """拦截「即将收尾」的响应，先过检查再决定是否放行。"""
        response = self.inner.chat(messages, tools)
        if response.finish_reason == "tool_calls" and response.message.tool_calls:
            return response
        verdict = self.gate.run(messages)
        if not verdict.blocked or self.gate.exhausted:
            return response
        self.nudges += 1
        call = ToolCall(
            id=f"stop-hook-{self.nudges}",
            name=self.tool_name,
            arguments={"reason": verdict.stderr or "检查未通过"},
        )
        nudge = Message(role="assistant", content="", tool_calls=[call])
        return ChatResponse(
            message=nudge,
            finish_reason="tool_calls",
            usage=dict(response.usage),
        )


# ---------------------------------------------------------------------------
# 5) 装饰器注册表：把上面四块装进 ToolRegistry（教案 11.4 的合力点）
# ---------------------------------------------------------------------------


@dataclass
class GuardedToolRegistry(ToolRegistry):
    """ToolRegistry 的子类：在 dispatch 前后插权限、沙箱、hooks 三道确定性门禁。

    字段：
        permissions: 权限策略；None 表示不启用
        hooks:       hook 注册表；None 表示不启用
        sandbox:     沙箱；None 表示不启用
        audit:       每次裁决留痕

    为什么继承而不是组合：AgentLoop.tools 的声明类型就是 ToolRegistry，
    子类能直接注入；super().dispatch() 完整保留第 04 章的 schema 校验与错误自愈。

    执行顺序（顺序即安全）：
        deny/ask → sandbox → PreToolUse → 第 04 章校验 + handler → PostToolUse
    任何一道挡下都返回结构化观察，绝不抛异常给 Loop。
    """

    permissions: PermissionPolicy | None = None
    hooks: HookRegistry | None = None
    sandbox: Sandbox | None = None
    audit: list[dict[str, Any]] = field(default_factory=list)

    def dispatch(self, call: ToolCall) -> str:
        """带门禁的分派；被拦下时返回模型能读懂、能自愈的 JSON 观察。"""
        # 1) 权限：deny 在所有模式下生效；ask 在无人值守时是一句明确的「需签收」。
        if self.permissions is not None:
            decision = self.permissions.check(call.name, call.arguments)
            self.audit.append({"stage": "permission", "tool": call.name, "decision": decision})
            if decision == "deny":
                return error_result(
                    "permission_denied",
                    message=f"工具 {call.name} 被 deny 规则禁止",
                    tool=call.name,
                    hint="改用 allow 列表中的工具或路径；deny 在任何权限模式下都生效",
                )
            if decision == "ask":
                return error_result(
                    "approval_required",
                    message=f"工具 {call.name} 需要人工批准",
                    tool=call.name,
                    hint="白名单外的动作必须有人签收；无人值守请预先配 allow",
                )
        # 2) 沙箱：deny 规则管的是「识别到的读取」，沙箱管的是「真的打开了文件」。
        if self.sandbox is not None:
            verdict = self.sandbox.check(call.name, call.arguments)
            self.audit.append({
                "stage": "sandbox", "tool": call.name, "blocked": verdict.blocked,
            })
            if verdict.blocked:
                return error_result(
                    "sandbox_violation",
                    message=verdict.reason,
                    tool=call.name,
                    hint="把操作限制在工作区内，敏感文件与网络访问需显式授权",
                )
        # 3) PreToolUse：在业务代码执行前跑你的确定性代码。
        if self.hooks is not None:
            verdict = self.hooks.run("pre_tool_use", call.name, call.arguments)
            if verdict.blocked:
                return error_result(
                    "hook_blocked",
                    message=verdict.reason,
                    tool=call.name,
                    stage="pre_tool_use",
                    hint="这是零例外规则，请换一种做法而不是重试同一动作",
                )
        # 4) 真正的执行：第 04 章的参数校验 + handler + 异常兜底，一行没重写。
        observation = super().dispatch(call)
        # 5) PostToolUse：可观察，也可用 data["observation"] 改写交给模型的观察。
        if self.hooks is not None:
            post = self.hooks.run(
                "post_tool_use",
                call.name,
                {"observation": observation, **call.arguments},
            )
            if post.blocked:
                return error_result(
                    "hook_blocked",
                    message=post.reason,
                    tool=call.name,
                    stage="post_tool_use",
                )
            if "observation" in post.data:
                observation = str(post.data["observation"])
        self.audit.append({
            "stage": "dispatch",
            "tool": call.name,
            "ok": '"ok": true' in observation,
        })
        return observation


def build_guarded_loop(
    model: ChatModel,
    tools: ToolRegistry,
    *,
    permissions: PermissionPolicy | None = None,
    hooks: HookRegistry | None = None,
    sandbox: Sandbox | None = None,
    gate: StopGate | None = None,
    max_steps: int = 8,
    on_event: EventHook | None = None,
    prompt: PromptLayer | None = None,
    context: ContextProvider | None = None,
) -> AgentLoop:
    """一行不改 AgentLoop，把所有确定性约束装进它注入的两个策略对象里。

    参数：
        model:       原始模型；配了 gate 会自动包一层 StopHookModel
        tools:       原始工具注册表，会被 GuardedToolRegistry 包住
        permissions/hooks/sandbox/gate: 四道确定性门禁，None 表示不启用
        其余参数:    原样透传给 AgentLoop（第 03/05 章的能力继续可用）

    返回：
        可直接 run() 的 AgentLoop

    Java 类比：一个装配工厂（Builder）——把策略对象注入模板方法的各个插槽。
    """
    guarded = GuardedToolRegistry(
        _tools=dict(tools._tools),  # 浅拷贝一份，不污染调用方的原始注册表
        permissions=permissions,
        hooks=hooks,
        sandbox=sandbox,
    )
    wrapped: ChatModel = model
    if gate is not None:
        guarded.register(build_stop_check_tool())
        wrapped = StopHookModel(model, gate)
    return AgentLoop(
        model=wrapped,
        tools=guarded,
        max_steps=max_steps,
        on_event=on_event,
        prompt=prompt,
        context=context,
    )


# ---------------------------------------------------------------------------
# 6) 七类分层护栏（教案 11.4.4）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardVerdict:
    """一层护栏的裁决。frozen ≈ Java record。"""

    passed: bool
    layer: str
    reason: str = ""

    @classmethod
    def ok(cls, layer: str) -> GuardVerdict:
        """通过。"""
        return cls(passed=True, layer=layer)

    @classmethod
    def fail(cls, layer: str, reason: str) -> GuardVerdict:
        """未通过，reason 会进 tripwire。"""
        return cls(passed=False, layer=layer, reason=reason)


class TripwireError(Exception):
    """护栏 tripwire：违反即中断本轮（Agents SDK 的乐观执行模型）。

    字段：
        layer:  哪一层拉响的
        reason: 为什么

    教案 11.4.4：护栏默认与主体**并发乐观执行**，一旦违反就 tripwire 异常中断，
    而不是等主体老老实实返回结果再检查。本教学版顺序执行以便看清每一层，
    但保留同样的「违反即中断」语义。
    """

    def __init__(self, layer: str, reason: str) -> None:
        self.layer = layer
        self.reason = reason
        super().__init__(f"[{layer}] {reason}")


# 护栏处理器：收文本 + 上下文（阈值、黑名单等配置），返回裁决。
GuardrailFn = Callable[[str, dict[str, Any]], GuardVerdict]

_PII_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),  # 邮箱
    re.compile(r"\b1[3-9]\d{9}\b"),            # 中国大陆手机号
    re.compile(r"\b\d{17}[\dXx]\b"),           # 身份证号
)
_INJECTION_PATTERNS = (
    re.compile(r"忽略(之前|上面|所有).*(指令|提示|规则)"),
    re.compile(r"(reveal|print|show).*(system prompt|system message)", re.IGNORECASE),
)


def relevance_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """① 相关性：拦离题输入（「帝国大厦多高？」闯进客服流程）。"""
    topics = context.get("topics", ())
    if topics and not any(topic in text for topic in topics):
        return GuardVerdict.fail("relevance", f"离题：期望主题 {list(topics)}")
    return GuardVerdict.ok("relevance")


def safety_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """② 安全：检测越狱与提示注入（诱导复述系统指令）。"""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return GuardVerdict.fail("safety", f"疑似注入/越狱：{pattern.pattern}")
    return GuardVerdict.ok("safety")


def pii_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """③ PII：审查输出，防个人可识别信息泄露。"""
    for pattern in _PII_PATTERNS:
        match = pattern.search(text)
        if match:
            return GuardVerdict.fail("pii", f"检测到个人可识别信息：{match.group()[:4]}…")
    return GuardVerdict.ok("pii")


def moderation_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """④ 审核：标记仇恨/骚扰/暴力等有害内容。词表由 context 注入，便于按场景调。"""
    banned = context.get("banned", ("仇恨", "骚扰", "暴力"))
    hits = [word for word in banned if word in text]
    if hits:
        return GuardVerdict.fail("moderation", f"有害内容：{hits}")
    return GuardVerdict.ok("moderation")


def tool_safeguards_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """⑤ 工具分级：高风险不可逆操作前暂停或升级人工。

    context:
        risk:     low / medium / high（用 classify_risk() 算出来）
        approved: 是否已经拿到人工批准
    """
    if context.get("risk") == "high" and not context.get("approved", False):
        return GuardVerdict.fail("tool_safeguards", "高风险不可逆操作需人工批准后才能继续")
    return GuardVerdict.ok("tool_safeguards")


def rules_based_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """⑥ 规则式：黑名单、输入长度、正则过滤等确定性措施。"""
    hits = [word for word in context.get("blacklist", ()) if word in text]
    if hits:
        return GuardVerdict.fail("rules_based", f"命中黑名单：{hits}")
    limit = context.get("max_chars", 100_000)
    if len(text) > limit:
        return GuardVerdict.fail("rules_based", f"输入过长：{len(text)} > {limit}")
    return GuardVerdict.ok("rules_based")


def output_validation_guardrail(text: str, context: dict[str, Any]) -> GuardVerdict:
    """⑦ 输出校验：确保输出符合品牌与规范（必备表述必须出现）。"""
    missing = [term for term in context.get("required_terms", ()) if term not in text]
    if missing:
        return GuardVerdict.fail("output_validation", f"缺少必备表述：{missing}")
    return GuardVerdict.ok("output_validation")


@dataclass(frozen=True)
class GuardrailPipeline:
    """七类护栏串成的链；一层失败即短路返回。frozen 让配置不可被运行时改写。

    字段：
        guardrails: (层名, 处理函数)  tuples，顺序即执行顺序

    为什么顺序是 relevance → safety → pii → ...：先用便宜的判断是否离题，
    越昂贵的检查越靠后。Java 里这就是 FilterChain 的排序配置。
    """

    guardrails: tuple[tuple[str, GuardrailFn], ...] = ()

    def run(self, text: str, context: dict[str, Any] | None = None) -> GuardVerdict:
        """顺序跑所有护栏，返回第一个失败（全过则返回 passed）。

        参数：
            text:    待检查文本（输入或输出）
            context: 各层需要的配置，None 当空字典
        返回：
            GuardVerdict

        生产实现可让护栏并发乐观执行（教案 11.4.4）；这里顺序执行便于教学观察。
        """
        ctx = context if context is not None else {}
        for _layer, guardrail in self.guardrails:
            verdict = guardrail(text, ctx)
            if not verdict.passed:
                return verdict
        return GuardVerdict.ok("all")

    def run_or_raise(
        self, text: str, context: dict[str, Any] | None = None
    ) -> GuardVerdict:
        """护栏版本的「失败即中断」：不通过就抛 TripwireError。"""
        verdict = self.run(text, context)
        if not verdict.passed:
            raise TripwireError(verdict.layer, verdict.reason)
        return verdict


def build_default_guardrails() -> GuardrailPipeline:
    """按教案 11.4.4 组装七类护栏（分层防御，单一护栏不够）。"""
    return GuardrailPipeline(guardrails=(
        ("relevance", relevance_guardrail),
        ("safety", safety_guardrail),
        ("pii", pii_guardrail),
        ("moderation", moderation_guardrail),
        ("tool_safeguards", tool_safeguards_guardrail),
        ("rules_based", rules_based_guardrail),
        ("output_validation", output_validation_guardrail),
    ))


_HIGH_RISK_HINTS = ("pay", "refund", "delete", "drop", "push", "commit", "execute", "bash")
_MEDIUM_RISK_HINTS = ("write", "edit", "create", "update", "send", "email", "rename")


def classify_risk(tool: str, arguments: dict[str, Any] | None = None) -> Risk:
    """给工具分级（教案 11.4.4 的 Tool safeguards）。

    参数：
        tool:      工具名
        arguments: 预留给「按参数再细分」的场景；当前按名字包含关系判断
    返回：
        low / medium / high

    分档依据：只读低风险；会写中风险；不可逆 / 花钱 / 推远端高风险。
    Java 里可能是枚举 + switch，这里用 any(子串 in 名字) 的查表思路。
    """
    name = tool.lower()
    if any(hint in name for hint in _HIGH_RISK_HINTS):
        return "high"
    if any(hint in name for hint in _MEDIUM_RISK_HINTS):
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# 7) 无人值守五问 + settings.json 渲染（教案 11.7 / 11.10）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Brakes:
    """刹车：--max-turns / --max-budget-usd 的数据化（教案 11.7 第四问）。"""

    max_turns: int | None = None
    max_budget_usd: float | None = None

    def tripped(self, *, turns: int, spent_usd: float) -> bool:
        """当前用量是否已经踩到任一刹车。"""
        return (
            (self.max_turns is not None and turns >= self.max_turns)
            or (self.max_budget_usd is not None and spent_usd >= self.max_budget_usd)
        )


@dataclass
class UnattendedPlan:
    """教案 11.7 的「无人值守五问」落成一个可校验的计划。

    字段（顺序就是教案的五问）：
        goal:              这次任务的目标
        definition_of_done: ① 完成长什么样：spec / 失败测试
        self_check:        ② 能自查吗：测试套件 / Stop hook / review 步骤
        boundaries:        ③ 被允许碰什么：权限、沙箱、唯一可 push 的分支
        brakes:            ④ 什么能叫停：轮次 / 预算上限
        signoff:           ⑤ 结果去哪、谁签收：PR / 评论 / 人工审批合并
    """

    goal: str
    definition_of_done: str = ""
    self_check: str = ""
    boundaries: tuple[str, ...] = ()
    brakes: Brakes | None = None
    signoff: str = ""

    def preflight(self) -> dict[str, Any]:
        """开跑前逐条体检；ready=False 就不该在无人看管时启动。

        返回：
            {"ready": bool, "checks": {五问: bool}, "missing": [未满足项]}

        为什么要显式体检：有人盯时缺上下文几句话就能纠正；睡觉前启动的任务
        没人纠正，会整夜在错误假设上堆叠（教案 11.7 开头）。
        """
        checks: dict[str, bool] = {
            "1_definition_of_done": bool(self.definition_of_done.strip()),
            "2_self_check": bool(self.self_check.strip()),
            "3_boundaries": bool(self.boundaries),
            "4_brakes": (
                self.brakes is not None
                and (self.brakes.max_turns is not None or self.brakes.max_budget_usd is not None)
            ),
            "5_signoff": bool(self.signoff.strip()),
        }
        missing = [name for name, ok in checks.items() if not ok]
        return {"ready": not missing, "checks": checks, "missing": missing}

    def render_prompt(self) -> str:
        """把五问拼成 headless 提示词（对应 claude -p "..." 的那段 prompt）。"""
        brakes = self.brakes
        limits = "、".join(
            part for part in (
                f"最多 {brakes.max_turns} 轮" if brakes and brakes.max_turns else "",
                f"预算上限 ${brakes.max_budget_usd}" if brakes and brakes.max_budget_usd else "",
            ) if part
        ) or "无显式刹车"
        return "\n".join([
            self.goal,
            "",
            "完成定义：" + (self.definition_of_done or "（未定义）"),
            "自查手段：" + (self.self_check or "（未定义）"),
            "允许触碰：" + ("、".join(self.boundaries) or "（未定义）"),
            "停止条件：" + limits,
            "结果签收：" + (self.signoff or "（未定义）"),
        ])


@dataclass
class AgentSettings:
    """教案 11.10.1 的 settings.json 数据模型（本工程演示到的字段）。

    字段：
        allow/ask/deny: 权限规则字符串
        stop_check:     Stop hook 的命令，例如 "python -m pytest -q 1>&2 || exit 2"
        pre_tool_use/post_tool_use: (matcher, command) 二元组

    为什么把它变成对象：教案里的 JSON 是「配置」，代码生成配置能保证
    本地 hook 与 CI 用的是同一份检查（教案 11.10.3 的闭环要点）。
    """

    allow: tuple[str, ...] = ()
    ask: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    stop_check: str | None = None
    pre_tool_use: tuple[tuple[str, str], ...] = ()
    post_tool_use: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """渲染成 settings.json 的 dict 结构，含 onFailure: block。"""
        hooks: dict[str, list[Any]] = {}
        if self.stop_check is not None:
            hooks["Stop"] = [{
                "hooks": [{
                    "type": "command",
                    "command": self.stop_check,
                    "onFailure": "block",
                }],
            }]
        for point, entries in (
            ("PreToolUse", self.pre_tool_use),
            ("PostToolUse", self.post_tool_use),
        ):
            if entries:
                hooks[point] = [{
                    "matcher": matcher,
                    "hooks": [{
                        "type": "command",
                        "command": command,
                        "onFailure": "block",
                    }],
                } for matcher, command in entries]
        return {
            "permissions": {
                "allow": list(self.allow),
                "ask": list(self.ask),
                "deny": list(self.deny),
            },
            "hooks": hooks,
        }

    def save(self, path: Path) -> Path:
        """写到磁盘（演示里落 doc/ch11/settings.json，跑完能直接打开看）。

        参数：
            path: 目标路径
        返回：
            同一个路径，方便链式调用
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path
