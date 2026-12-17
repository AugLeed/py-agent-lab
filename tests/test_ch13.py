"""第 13 章验收：前沿展望——共识 / 方法论 / 六周路线 / 反模式体检。

全部用 tempfile 造样例项目，不联网、不需要 API Key。
这一章不碰 Loop，所以测试只验证「静态知识结构化 + 体检器扫文件」两类行为。
沿用 ch10/ch11/ch12 约定：测试临时目录用 tempfile（本环境 tmp_path 有 EEXIST 冲突）。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agentlab.kernel.frontier import (
    ANTI_PATTERNS,
    CONSENSUS,
    METHODOLOGY_ONE_LINER,
    SIX_WEEKS,
    AntiPattern,
    AuditFinding,
    ConsensusPoint,
    ProjectAudit,
    WeekPlan,
    _check_claude_md_size,
    _check_deterministic_guard,
    _check_eval_baseline,
    _check_no_strongest_everywhere,
    _check_unattended_brakes,
    audit_project,
    consensus_table,
    final_summary,
    methodology_breakdown,
    roadmap_table,
)

# ---------------------------------------------------------------------------
# 1) 趋势共识（13.1）
# ---------------------------------------------------------------------------


def test_consensus_has_seven_points() -> None:
    """教案 13.1 的七条架构共识一条不少。"""
    assert len(CONSENSUS) == 7
    assert all(isinstance(point, ConsensusPoint) for point in CONSENSUS)


def test_consensus_points_map_to_modules() -> None:
    """每条共识都要能追溯到本项目模块，不能是空口号。"""
    for point in CONSENSUS:
        assert point.claim
        assert point.evidence
        assert ".py" in point.module  # 必须指向具体文件
        assert "ch" in point.module  # 必须指向具体章节


def test_consensus_as_dict_is_json_serializable() -> None:
    """结构化数据要能落盘做 diff（对应全书『报告可 diff』的纪律）。"""
    data = [point.as_dict() for point in CONSENSUS]
    assert json.loads(json.dumps(data, ensure_ascii=False)) == data


def test_consensus_table_fixed_columns() -> None:
    """表头固定两列，行数 = 共识数 + 表头。"""
    table = consensus_table()
    lines = table.splitlines()
    assert lines[0] == "title | module"
    assert len(lines) == len(CONSENSUS) + 1
    assert all(line.count(" | ") == 1 for line in lines)


# ---------------------------------------------------------------------------
# 2) 方法论一句话（13.2）
# ---------------------------------------------------------------------------


def test_methodology_one_liner_mentions_both_halves() -> None:
    """原句必须同时含「高信号窗口」和「搭架强制执行」两半。"""
    assert "高信号窗口" in METHODOLOGY_ONE_LINER
    assert "强制执行" in METHODOLOGY_ONE_LINER


def test_methodology_breakdown_has_three_parts() -> None:
    """教案 13.2 把一句话拆成三要素，各自映射到章节。"""
    parts = methodology_breakdown()
    assert len(parts) == 3
    assert [p.keyword for p in parts] == [
        "最小的高信号窗口",
        "不可变的安全与质量边界",
        "由搭架强制执行，不靠模型记得",
    ]
    for part in parts:
        assert "ch" in part.chapters
        assert part.explanation


def test_methodology_breakdown_is_immutable() -> None:
    """每次返回新 tuple；调用方改不动（frozen dataclass + tuple）。"""
    first = methodology_breakdown()
    second = methodology_breakdown()
    assert first is not second
    assert first == second
    with pytest.raises((AttributeError, TypeError)):
        first[0].keyword = "改掉"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 3) 六周路线（13.3.1）
# ---------------------------------------------------------------------------


def test_six_weeks_has_six_plans() -> None:
    """教案 13.3.1 的六周路线一条不少，周次连续 1–6。"""
    assert len(SIX_WEEKS) == 6
    assert [plan.week for plan in SIX_WEEKS] == list(range(1, 7))
    assert all(isinstance(plan, WeekPlan) for plan in SIX_WEEKS)


def test_week_plans_reference_chapters() -> None:
    """每周都要映射到章节编号，且章节存成结构化 tuple。"""
    for plan in SIX_WEEKS:
        assert plan.goal
        assert isinstance(plan.chapters, tuple)
        assert plan.chapters  # 非空


def test_roadmap_table_columns() -> None:
    """路线表三列：week | goal | chapters。"""
    lines = roadmap_table().splitlines()
    assert lines[0] == "week | goal | chapters"
    assert len(lines) == len(SIX_WEEKS) + 1
    assert all(line.count(" | ") == 2 for line in lines)


# ---------------------------------------------------------------------------
# 4) 反模式清单（13.4）
# ---------------------------------------------------------------------------


def test_anti_patterns_have_eight_entries() -> None:
    """教案 13.4 的八条反模式一条不少。"""
    assert len(ANTI_PATTERNS) == 8
    assert all(isinstance(item, AntiPattern) for item in ANTI_PATTERNS)


def test_anti_patterns_have_five_auto_checks() -> None:
    """八条里五条有机械探针，其余三条如实标成人工审查。"""
    auto = [item for item in ANTI_PATTERNS if item.check is not None]
    assert len(auto) == 5
    assert len(ANTI_PATTERNS) - len(auto) == 3


def test_anti_pattern_fields_complete() -> None:
    """每条反模式都要有「为什么错 + 正解 + 对应护栏」，缺一不可。"""
    for pattern in ANTI_PATTERNS:
        assert pattern.why_wrong
        assert point_has_fix(pattern)
        assert pattern.guard


def point_guard_is_nonempty(pattern: AntiPattern) -> bool:
    """辅助判定：每条反模式都要有 guard 字段（避免空字符串漏检）。"""
    return bool(pattern.guard)


def point_has_fix(pattern: AntiPattern) -> bool:
    """辅助断言：fix 字段非空；单独成函数便于读测试意图。"""
    return bool(pattern.fix)


def test_anti_pattern_as_dict_flags_auto_checkable() -> None:
    """序列化要如实标注是否可自动检查，避免『假自动化』误导。"""
    data = [p.as_dict() for p in ANTI_PATTERNS]
    assert sum(1 for d in data if d["auto_checkable"]) == 5


# ---------------------------------------------------------------------------
# 5) 体检器：单条探针的正反两例
# ---------------------------------------------------------------------------


def test_claude_md_size_probe() -> None:
    """CLAUDE.md 超 200 行报警，未超或不存在都通过。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 不存在 → 不踩坑
        violated, evidence = _check_claude_md_size(root)
        assert violated is False
        assert "无 CLAUDE.md" in evidence

        # 201 行 → 踩坑
        (root / "CLAUDE.md").write_text("\n".join(["x"] * 201), encoding="utf-8")
        violated, evidence = _check_claude_md_size(root)
        assert violated is True
        assert "201" in evidence

        # 200 行 → 边界通过
        (root / "CLAUDE.md").write_text("\n".join(["x"] * 200), encoding="utf-8")
        violated, _ = _check_claude_md_size(root)
        assert violated is False


def test_eval_baseline_probe() -> None:
    """既无评测模块又无报告 → 踩坑；补上任一组合则通过。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert _check_eval_baseline(root)[0] is True  # 空项目踩坑

        kernel = root / "src" / "agentlab" / "kernel"
        kernel.mkdir(parents=True)
        (kernel / "evaluation.py").write_text("# eval", encoding="utf-8")
        assert _check_eval_baseline(root)[0] is True  # 只有模块还不够

        (root / "eval_report.json").write_text("{}", encoding="utf-8")
        assert _check_eval_baseline(root)[0] is False  # 模块 + 报告才通过


def test_model_router_probe() -> None:
    """没有 ModelRouter / ROUTING → 踩坑；有则通过。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert _check_no_strongest_everywhere(root)[0] is True

        kernel = root / "src" / "agentlab" / "kernel"
        kernel.mkdir(parents=True)
        (kernel / "performance.py").write_text("class ModelRouter: pass", encoding="utf-8")
        assert _check_no_strongest_everywhere(root)[0] is False


def test_deterministic_guard_probe() -> None:
    """没有 Sandbox + deny → 踩坑；两者都有则通过。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert _check_deterministic_guard(root)[0] is True

        kernel = root / "src" / "agentlab" / "kernel"
        kernel.mkdir(parents=True)
        (kernel / "guardrails.py").write_text("class Sandbox: deny = True", encoding="utf-8")
        assert _check_deterministic_guard(root)[0] is False


def test_unattended_brakes_probe() -> None:
    """找不到任何刹车关键字 → 踩坑；有 Brakes 则通过。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert _check_unattended_brakes(root)[0] is True

        kernel = root / "src" / "agentlab" / "kernel"
        kernel.mkdir(parents=True)
        (kernel / "guardrails.py").write_text("class Brakes: pass", encoding="utf-8")
        assert _check_unattended_brakes(root)[0] is False


# ---------------------------------------------------------------------------
# 6) 体检器整体行为
# ---------------------------------------------------------------------------


def test_audit_empty_project_violates_auto_checks() -> None:
    """空项目：四条自动探针踩坑，CLAUDE.md 探针因文件不存在判 PASS，三条人工项 SKIP。"""
    with tempfile.TemporaryDirectory() as td:
        audit = audit_project(Path(td))
        assert len(audit.findings) == 8
        # 评测基线 / 路由 / 确定性约束 / 刹车 四项踩坑；CLAUDE.md 未使用约定不算违规
        assert len(audit.violations) == 4
        assert audit.passed is False
        assert sum(1 for f in audit.findings if not f.auto_checked) == 3
        assert sum(1 for f in audit.findings if f.auto_checked and not f.violated) == 1


def test_audit_full_project_passes() -> None:
    """造齐所有护栏的项目：自动检查全过。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        kernel = root / "src" / "agentlab" / "kernel"
        kernel.mkdir(parents=True)
        (kernel / "evaluation.py").write_text("# eval", encoding="utf-8")
        (root / "eval_report.json").write_text("{}", encoding="utf-8")
        (kernel / "performance.py").write_text("class ModelRouter: pass", encoding="utf-8")
        (kernel / "guardrails.py").write_text(
            "class Sandbox: deny=True\nclass Brakes: pass", encoding="utf-8"
        )
        audit = audit_project(root)
        assert audit.passed is True
        assert audit.violations == ()
        assert audit.as_dict()["passed"] is True


def test_audit_respects_pattern_subset() -> None:
    """可传反模式子集：只检查传进来的那几条。"""
    subset = (ANTI_PATTERNS[0], ANTI_PATTERNS[1])  # 一条自动 + 一条人工
    with tempfile.TemporaryDirectory() as td:
        audit = audit_project(Path(td), patterns=subset)
        assert len(audit.findings) == 2
        assert sum(1 for f in audit.findings if not f.auto_checked) == 1


def test_audit_render_has_three_statuses() -> None:
    """渲染表用 PASS / VIOLATION / SKIP 三态，不造假自动化。"""
    with tempfile.TemporaryDirectory() as td:
        rendered = audit_project(Path(td)).render()
        lines = rendered.splitlines()
        assert lines[0] == "status | name | evidence"
        assert any(line.startswith("VIOLATION") for line in lines)
        assert any(line.startswith("SKIP") for line in lines)


def test_audit_report_is_diffable() -> None:
    """报告转 dict 后能 JSON 序列化，两次运行结果一致（可 diff）。"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        first = audit_project(root).as_dict()
        second = audit_project(root).as_dict()
        assert first == second
        assert json.loads(json.dumps(first, ensure_ascii=False)) == first


def test_audit_finding_immutable() -> None:
    """体检结果是 frozen dataclass，生成后不可变。"""
    finding = AuditFinding("x", violated=False, evidence="ok", auto_checked=True)
    with pytest.raises((AttributeError, TypeError)):
        finding.violated = True  # type: ignore[misc]


def test_project_audit_violations_filters_correctly() -> None:
    """violations 只返回踩坑项，passed 与之一致。"""
    audit = ProjectAudit(
        findings=(
            AuditFinding("A", violated=True, evidence="bad", auto_checked=True),
            AuditFinding("B", violated=False, evidence="ok", auto_checked=True),
        )
    )
    assert [f.name for f in audit.violations] == ["A"]
    assert audit.passed is False


# ---------------------------------------------------------------------------
# 7) 全书收束（13.5）
# ---------------------------------------------------------------------------


def test_final_summary_has_mainline_and_goal() -> None:
    """收束语拆成主线和达成标准，给出可判定的『学完没有』。"""
    summary = final_summary()
    assert "上下文" in summary.mainline
    assert "机械层" in summary.mainline
    assert "软件智能体" in summary.achieved_when


def test_final_summary_serializable() -> None:
    """收束语同样能落盘。"""
    data = final_summary().as_dict()
    assert json.loads(json.dumps(data, ensure_ascii=False)) == data
