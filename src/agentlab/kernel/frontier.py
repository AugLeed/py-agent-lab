"""第 13 章 · 前沿展望 —— 全书收束：趋势共识 / 方法论 / 六周路线 / 反模式体检。

这一章和前 12 章性质不同：**不引入任何新能力层**，Loop 一行不改。
它是「把全书串起来」的一层——把教案里原本散落在文字里的静态知识
（共识、路线、避坑清单）变成可查询、可渲染、可自检的代码。

落地成四组能力：

1. ConsensusPoint / CONSENSUS  —— 13.1 两家的七条架构共识，每条映射到本项目模块（13.1）
2. methodology_breakdown()      —— 13.2 把「一句话方法论」拆成三要素，各自对应哪些章节
3. WeekPlan / SIX_WEEKS         —— 13.3.1 六周进阶路线 + roadmap_table() 渲染
4. AntiPattern / AUDIT_RULES    —— 13.4 八类反模式 + audit_project() 扫真实项目文件体检

设计原则：
    **反模式不能只写在文档里让人「记住」——那正是全书反对的做法。**
    所以 audit_project() 把每条反模式变成一条机械检查：给它一个项目根目录，
    它去扫文件、数行数、找模块，返回能进版本库 diff 的结构化报告。
    这就是 13.5 全书收束那句话的自我实践：
    「把不可退让的约束，交给不会遗忘的机械层」。

Java 类比：
    共识表 ≈ 一份 @Immutable 的架构决策记录（ADR）枚举；
    体检器 ≈ ArchUnit 的架构规则测试（扫包结构、断言分层约束），
    只不过这里扫的是教学项目的文件与行数，且报告可落盘 diff。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 1) 趋势共识（教案 13.1）：七条架构共识，每条映射到本项目模块
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConsensusPoint:
    """一条两家（Anthropic + OpenAI）已经收敛的架构共识。

    字段设计成「主张 + 证据 + 落地」三段，是为了让共识不只停留在口号：
    - claim   : 共识本身（一句话）
    - evidence: 支撑它的官方证据或数据点（教案里引用的）
    - module  : 本项目里哪一章/哪个文件实现了它（可追溯到代码）

    frozen=True ≈ Java record：共识是事实陈述，不该被运行时改写。
    """

    title: str
    claim: str
    evidence: str
    module: str

    def as_dict(self) -> dict[str, Any]:
        """转 dict，供报告落盘做 diff（和 ch12 的 EvalReport 一致）。"""
        return {
            "title": self.title,
            "claim": self.claim,
            "evidence": self.evidence,
            "module": self.module,
        }


# 教案 13.1 的七条共识。module 字段指向本项目具体文件，形成「教案 → 代码」的可追溯链。
CONSENSUS: tuple[ConsensusPoint, ...] = (
    ConsensusPoint(
        title="上下文是有限资源",
        claim="context rot / attention budget / 边际收益递减——上下文要主动管理",
        evidence="两家都用同一套语言论证：塞得越多，信号密度越低",
        module="context.py / policy.py（ch05、ch07）",
    ),
    ConsensusPoint(
        title="三原语成为标配",
        claim="Compaction / Clearing / Memory 升级为一等公民 API",
        evidence="OpenAI 侧对应 compact / thinking 保留 / session memory",
        module="context.py / policy.py / memory.py（ch05–ch07）",
    ),
    ConsensusPoint(
        title="保留推理 + 压缩是长 Agent 地基",
        claim="滚动截断会丢推理，压缩优于截断",
        evidence="ARC-AGI-3 ×3 且输出 token ÷6；Claude +39% / 100 轮搜索 token -84%",
        module="memory.py / context.py（ch02、ch05、ch12）",
    ),
    ConsensusPoint(
        title="静态在前 + 精确前缀",
        claim="静态内容放前、动态放后，保持精确前缀才能让缓存命中",
        evidence="Codex 循环与 OpenAI deployment checklist 完全一致",
        module="prompt.py / context.py / performance.py（ch03、ch05、ch12）",
    ),
    ConsensusPoint(
        title="确定性约束 + 无人值守守门",
        claim="安全底板由框架强制，不靠模型记得",
        evidence="hooks / deny / sandbox + 无人值守五问与刹车",
        module="guardrails.py（ch11）",
    ),
    ConsensusPoint(
        title="简洁性优先",
        claim="先找最简单可行方案，只在复杂度明确改善结果时才升级",
        evidence="Anthropic 六模式谱系 + OpenAI『先单智能体再多智能体』",
        module="loop.py / subagent.py（ch02、ch10）",
    ),
    ConsensusPoint(
        title="能力扩展走向标准化",
        claim="连接层与知识层都变成可移植的生态资产",
        evidence="MCP（Anthropic 发起、OpenAI 支持）/ Skills（agentskills.io 开放标准）",
        module="mcp.py / skills.py（ch08、ch09）",
    ),
)


def consensus_table(points: Sequence[ConsensusPoint] = CONSENSUS) -> str:
    """把共识渲染成固定列宽的纯文本表，方便进版本库 diff。

    列固定为 title / module，证据在结构化数据里但表格不铺开——
    和 ch12 render_table() 同样的取舍：表要窄到能一眼比较。
    """
    lines = ["title | module"]
    for point in points:
        lines.append(f"{point.title} | {point.module}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2) 方法论一句话（教案 13.2）：拆成三要素，各自对应章节
# ---------------------------------------------------------------------------

# 教案 13.2 的原句，原样保留作为唯一事实来源（single source of truth）。
METHODOLOGY_ONE_LINER: str = (
    "让模型『眼之所见』永远是最小的高信号窗口；"
    "让不可变的安全与质量边界永远由搭架强制执行，而不是靠模型记得。"
)


@dataclass(frozen=True)
class MethodologyPart:
    """方法论一句话拆出的一要素：关键词 + 解释 + 对应章节。"""

    keyword: str
    explanation: str
    chapters: str

    def as_dict(self) -> dict[str, Any]:
        """转 dict 供报告使用。"""
        return {
            "keyword": self.keyword,
            "explanation": self.explanation,
            "chapters": self.chapters,
        }


def methodology_breakdown() -> tuple[MethodologyPart, ...]:
    """把一句话方法论拆成教案 13.2 的三个要素。

    为什么做成函数而不是常量：让读者每次调用都看到「这句话 -> 三部分 -> 章节」
    的映射关系，而不是把解释埋在文档里。返回 tuple 不可变，调用方改不动。
    """
    return (
        MethodologyPart(
            keyword="最小的高信号窗口",
            explanation="模型只该看到当前最相关的少量 token——上下文层 + 三原语 + 会话记忆",
            chapters="ch01 / ch02 / ch03 / ch04 / ch06",
        ),
        MethodologyPart(
            keyword="不可变的安全与质量边界",
            explanation="『必须/绝不』的规则不能指望模型自觉遵守，要搬进框架强制层",
            chapters="ch07 / ch11 / ch12",
        ),
        MethodologyPart(
            keyword="由搭架强制执行，不靠模型记得",
            explanation="hooks / deny / sandbox / 无人值守五问 + 能运行的检查（exit 2）",
            chapters="ch11 / ch12",
        ),
    )


# ---------------------------------------------------------------------------
# 3) 六周路线（教案 13.3.1）：目标 + 章节映射
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeekPlan:
    """六周进阶路线里的一周：目标 + 对应章节编号。

    为什么把章节存成 tuple[str, ...] 而不是字符串：
    结构化后能回答「哪些周用到 ch05」这类查询，字符串只能靠人眼扫。
    """

    week: int
    goal: str
    chapters: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """转 dict 供渲染与落盘。"""
        return {"week": self.week, "goal": self.goal, "chapters": list(self.chapters)}


# 教案 13.3.1 的原表；章节号压缩成字符串元组（如 "05.1-5.4" 保留教案写法）。
SIX_WEEKS: tuple[WeekPlan, ...] = (
    WeekPlan(1, "跑通带工具调用的单 Agent", ("01", "02", "05.1-5.4")),
    WeekPlan(2, "接入提示缓存，测 prefix 稳定", ("05.5", "06.2", "06.9")),
    WeekPlan(3, "加里程碑 Compaction，量化收益", ("03.1", "04.3", "09.3")),
    WeekPlan(4, "加 Clearing + PTCC，压住大结果", ("03.2", "06.5")),
    WeekPlan(5, "加 Memory 与跨会话续作", ("03.3", "04")),
    WeekPlan(6, "工程化：hooks/权限/无人值守 + 评测", ("06", "07", "08")),
)


def roadmap_table(weeks: Sequence[WeekPlan] = SIX_WEEKS) -> str:
    """把六周路线渲染成表：week | goal | chapters。

    这张表是「学习路径」本身——和最终回答里的 Day 1–45 呼应：
    Day 表按天拆，这里按周收敛，两者共用同一套章节编号。
    """
    lines = ["week | goal | chapters"]
    for plan in weeks:
        lines.append(
            f"{plan.week} | {plan.goal} | {','.join(plan.chapters)}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4) 反模式（教案 13.4）：八类坑 + 可运行的体检器
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AntiPattern:
    """一条反模式：名字 / 为什么错 / 正解 / 对应本项目哪条护栏。

    check 字段是可选的「机械探针」：给定一个项目根目录，返回 (是否踩坑, 证据)。
    有探针的反模式能被 audit_project() 自动体检；没有的（如「事后删历史」）
    只能靠代码审查——诚实标注，不假装能自动查。

    field(compare=False) 让 frozen dataclass 仍能比较——Callable 不可比较，
    exclude 掉它，其余字段照常做值比较（≈ Java record 忽略非状态字段）。
    """

    name: str
    why_wrong: str
    fix: str
    guard: str
    check: Callable[[Path], tuple[bool, str]] | None = field(default=None, compare=False)

    def as_dict(self) -> dict[str, Any]:
        """转 dict；check 是函数，不序列化，只输出人类可读字段。"""
        return {
            "name": self.name,
            "why_wrong": self.why_wrong,
            "fix": self.fix,
            "guard": self.guard,
            "auto_checkable": self.check is not None,
        }


# --- 探针辅助：读一个文件的文本，文件不存在返回空串 -------------------------


def _read_file(path: Path) -> str:
    """安全读文件：不存在/读失败都当空串，体检器不该因为缺文件而崩。"""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _check_claude_md_size(root: Path) -> tuple[bool, str]:
    """CLAUDE.md ≤200 行（教案 13.4：写成 500 行会稀释注意力）。

    返回 (踩坑?, 证据)：踩坑=True 表示行数超标。
    """
    path = root / "CLAUDE.md"
    if not path.exists():
        return False, "无 CLAUDE.md（未使用此约定）"
    lines = _read_file(path).splitlines()
    over = len(lines) > 200
    return over, f"CLAUDE.md 共 {len(lines)} 行（阈值 200）"


def _check_eval_baseline(root: Path) -> tuple[bool, str]:
    """三件套全开、从不评测 → 必须有评测模块与报告才算有基线。

    踩坑=True 表示既没有 evaluation 模块、也没有评测报告。
    """
    has_module = any(
        (root / "src" / "agentlab" / "kernel" / name).exists()
        or (root / name).exists()
        for name in ("evaluation.py",)
    )
    has_report = any(root.rglob("eval_report.json"))
    ok = has_module and has_report
    return not ok, f"评测模块={has_module}，评测报告={has_report}"


def _check_no_strongest_everywhere(root: Path) -> tuple[bool, str]:
    """每请求都走最强模型 → 有 ModelRouter 就算有路由能力。

    踩坑=True 表示源码里既没有 ModelRouter 也没有路由表。
    """
    source = _read_file(root / "src" / "agentlab" / "kernel" / "performance.py")
    if not source:
        source = _read_file(root / "performance.py")
    has_router = "class ModelRouter" in source or "ROUTING" in source
    return not has_router, f"发现模型路由={has_router}"


def _check_deterministic_guard(root: Path) -> tuple[bool, str]:
    """把『零例外』规则写在提示词里 → 必须有确定性约束模块兜底。

    踩坑=True 表示既没有 guardrails 模块、也没有 sandbox/deny 关键字。
    """
    source = _read_file(root / "src" / "agentlab" / "kernel" / "guardrails.py")
    if not source:
        source = _read_file(root / "guardrails.py")
    has_guard = "class Sandbox" in source and ("deny" in source.lower())
    return not has_guard, f"发现确定性约束模块={has_guard}"


def _check_unattended_brakes(root: Path) -> tuple[bool, str]:
    """无人值守不加预算/轮次上限 → 必须有刹车配置。

    踩坑=True 表示源码里找不到 max_turns / max_budget / Brakes 任一。
    """
    sources = []
    for rel in (
        "src/agentlab/kernel/guardrails.py",
        "src/agentlab/kernel/performance.py",
    ):
        sources.append(_read_file(root / rel))
    combined = "\n".join(sources)
    has_brakes = any(
        token in combined
        for token in ("max_turns", "max_budget", "Brakes", "block_cap")
    )
    return not has_brakes, f"发现轮次/预算刹车={has_brakes}"


# 教案 13.4 八条反模式，逐条落地；有探针的四条可被 audit_project() 自动查。
ANTI_PATTERNS: tuple[AntiPattern, ...] = (
    AntiPattern(
        name="三件套全开、从不评测",
        why_wrong="成本高、复杂度高，可能还变差",
        fix="先 profiling + 对照实验，用数据决定开哪几件",
        guard="performance.py + evaluation.py（ch12）",
        check=_check_eval_baseline,
    ),
    AntiPattern(
        name="编辑/改写压缩产物",
        why_wrong="破坏机器状态，模型续不上",
        fix="压缩产物原样透传（machine state）",
        guard="policy.py 的 Compaction 铁律（ch07）",
    ),
    AntiPattern(
        name="事后删历史以省 token",
        why_wrong="触发 prefix_mismatch，丢推理",
        fix="首发送前就缩短，保持精确前缀",
        guard="context.py audit_prefix + performance.py prefix_mismatch（ch05、ch12）",
    ),
    AntiPattern(
        name="每请求都走最强模型",
        why_wrong="成本爆炸、延迟高",
        fix="按负载路由：分类用小模型、研究用大模型",
        guard="performance.py ModelRouter（ch12）",
        check=_check_no_strongest_everywhere,
    ),
    AntiPattern(
        name="CLAUDE.md 写成 500 行",
        why_wrong="稀释注意力、加剧 context rot",
        fix="≤200 行 + rules 分层",
        guard="agentlab 的 prompt.py 四段式（ch03）",
        check=_check_claude_md_size,
    ),
    AntiPattern(
        name="把『零例外』规则写在提示词里",
        why_wrong="模型可决定不遵守",
        fix="搬进 hooks / deny / sandbox",
        guard="guardrails.py 确定性约束（ch11）",
        check=_check_deterministic_guard,
    ),
    AntiPattern(
        name="用会丢推理的通用框架做评测",
        why_wrong="测到的是框架短板，不是模型能力",
        fix="评测贴合生产的 Responses 设置（保留推理 + 压缩）",
        guard="evaluation.py InfraConfig（ch12）",
    ),
    AntiPattern(
        name="无人值守不加预算/轮次上限",
        why_wrong="烧钱、跑偏过夜",
        fix="--max-turns / --max-budget-usd + effort 限制",
        guard="guardrails.py Brakes / StopGate block_cap（ch11、ch12）",
        check=_check_unattended_brakes,
    ),
)


@dataclass(frozen=True)
class AuditFinding:
    """一条体检结果：反模式名 + 是否踩坑 + 证据 + 是否可自动检查。

    violated=True 表示踩坑（需要修）；False 表示通过。
    命名遵循「结果导向」：看到 finding.violated 就知道要不要 action。
    """

    name: str
    violated: bool
    evidence: str
    auto_checked: bool

    def as_dict(self) -> dict[str, Any]:
        """转 dict 供报告落盘。"""
        return {
            "name": self.name,
            "violated": self.violated,
            "evidence": self.evidence,
            "auto_checked": self.auto_checked,
        }


@dataclass(frozen=True)
class ProjectAudit:
    """一次项目体检的完整结果：逐条结论 + 汇总。

    frozen + tuple 字段：报告一旦生成就不可变，能安全落盘做 diff。
    """

    findings: tuple[AuditFinding, ...]

    @property
    def violations(self) -> tuple[AuditFinding, ...]:
        """只取踩坑的条目——CI 里只关心这些。"""
        return tuple(f for f in self.findings if f.violated)

    @property
    def passed(self) -> bool:
        """是否全部通过（无人值守门禁可直接读这个布尔值）。"""
        return not self.violations

    def as_dict(self) -> dict[str, Any]:
        """整体转 dict，写进 doc/ch13/audit.json，跑两次可 diff。"""
        return {
            "passed": self.passed,
            "auto_checkable": sum(1 for f in self.findings if f.auto_checked),
            "violations": len(self.violations),
            "findings": [f.as_dict() for f in self.findings],
        }

    def render(self) -> str:
        """渲染成可读文本表：status | name | evidence。

        status 用 PASS/VIOLATION/SKIP 三态，SKIP 表示这条反模式没有机械探针，
        只能人工审查——如实标注，避免「假自动化」的误导。
        """
        lines = ["status | name | evidence"]
        for finding in self.findings:
            if not finding.auto_checked:
                status = "SKIP"
            elif finding.violated:
                status = "VIOLATION"
            else:
                status = "PASS"
            lines.append(f"{status} | {finding.name} | {finding.evidence}")
        return "\n".join(lines)


def audit_project(
    root: Path, patterns: Sequence[AntiPattern] = ANTI_PATTERNS
) -> ProjectAudit:
    """扫描一个真实项目目录，把可自动检查的反模式跑一遍。

    这就是本章的核心装置：把 13.4 的「避坑清单」从文档搬进代码。
    给它任意项目根目录，它返回一份能进版本库 diff 的体检报告。

    参数:
        root     : 项目根目录（本仓库传 PROJECT_ROOT）
        patterns : 要检查的反模式集合，默认全部 8 条；测试可传子集

    返回:
        ProjectAudit：每条反模式一个 finding，带 PASS/VIOLATION/SKIP 三态。
    """
    findings: list[AuditFinding] = []
    for pattern in patterns:
        if pattern.check is None:
            # 没有探针 → 如实标 SKIP，不假装查过（对应教案里只能人工审的条目）
            findings.append(
                AuditFinding(
                    name=pattern.name,
                    violated=False,
                    evidence="无机械探针，需人工审查",
                    auto_checked=False,
                )
            )
            continue
        violated, evidence = pattern.check(root)
        findings.append(
            AuditFinding(
                name=pattern.name,
                violated=violated,
                evidence=evidence,
                auto_checked=True,
            )
        )
    return ProjectAudit(findings=tuple(findings))


# ---------------------------------------------------------------------------
# 5) 全书收束（教案 13.5）：把主线一句话固化成结构化数据
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClosingStatement:
    """全书收束：主线 + 达成标准（教案 13.5）。

    拆成 mainline / achieved_when 两段，是为了让「学完没有」有可判定的标准，
    而不是一句读后感。
    """

    mainline: str
    achieved_when: str

    def as_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return {
            "mainline": self.mainline,
            "achieved_when": self.achieved_when,
        }


def final_summary() -> ClosingStatement:
    """返回教案 13.5 的全书收束语，结构化。"""
    return ClosingStatement(
        mainline=(
            "在有限的上下文里，做最聪明的取舍；"
            "把不可退让的约束，交给不会遗忘的机械层。"
        ),
        achieved_when=(
            "构建的不再是『会聊天的脚本』，而是"
            "一个能长时间、在真实环境中持续收敛到目标的软件智能体。"
        ),
    )
