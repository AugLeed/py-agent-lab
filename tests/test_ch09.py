"""第 09 章验收：Skills 三层渐进式披露 + 捆绑脚本确定性执行。

用临时目录造技能包，测试结束自动清理；不联网、不需要 API Key。
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import ChatModel
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall
from agentlab.kernel.skills import (
    SKILL_FILENAME,
    SkillError,
    SkillRegistry,
    SkillSecurityError,
    build_skill_registry,
    parse_frontmatter,
    write_demo_skill_pack,
)


@pytest.fixture
def skill_root() -> Iterator[Path]:
    """每例一套干净技能包（用标准库临时目录，避免 pytest tmp_path 在沙箱里的 EEXIST）。"""
    with tempfile.TemporaryDirectory() as tmp:
        yield write_demo_skill_pack(tmp)


def registry_at(root: Path, **kwargs: Any) -> SkillRegistry:
    """小工具：按测试需要调整截断上限 / 超时。"""
    return SkillRegistry.discover(root, **kwargs)


class SkillUseModel(ChatModel):
    """演示模型：先加载技能正文，看到观察后收尾。"""

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        if messages[-1].role == "tool":
            return ChatResponse(Message("assistant", "已按技能流程完成"))
        return ChatResponse(
            Message(
                "assistant",
                "",
                tool_calls=[ToolCall("c1", "skill_load", {"skill": "pdf"})],
            ),
            finish_reason="tool_calls",
        )


# ---- 第 ① 层：frontmatter 与发现 ----


def test_parse_frontmatter_folds_continuation_lines() -> None:
    text = """---
name: pdf
description: 提取 PDF 表单字段、填写表单、合并文档。
  当用户要求处理 PDF 表单时使用。
version: "1.2"
---

# PDF 处理
正文第一行
"""
    meta, body = parse_frontmatter(text)
    assert meta["name"] == "pdf"
    assert "合并文档" in meta["description"] and "当用户要求" in meta["description"]
    assert meta["version"] == "1.2"  # 引号被剥掉
    assert body.startswith("# PDF 处理")


def test_parse_frontmatter_rejects_bad_files() -> None:
    with pytest.raises(SkillError, match="必须以 ---"):
        parse_frontmatter("# 没有 frontmatter")
    with pytest.raises(SkillError, match="闭合"):
        parse_frontmatter("---\nname: pdf\n\n正文")


def test_discover_finds_skills_and_rejects_duplicate_names(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    assert sorted(registry.skills) == ["pdf", "weekly-report"]
    # discover 内部 resolve() 过；macOS 上 /var 会被解析成 /private/var。
    assert registry.skills["pdf"].meta.root == (skill_root / "pdf").resolve()

    # 复制一份同名技能 → 发现阶段就该报错，不能静默覆盖。
    duplicate = skill_root / "copies" / "other"
    duplicate.mkdir(parents=True)
    (duplicate / SKILL_FILENAME).write_bytes((skill_root / "pdf" / SKILL_FILENAME).read_bytes())
    with pytest.raises(SkillError, match="重复技能名"):
        registry_at(skill_root)


def test_discover_requires_description(skill_root: Path) -> None:
    (skill_root / "bad").mkdir()
    (skill_root / "bad" / SKILL_FILENAME).write_text(
        "---\nname: bad\n---\n正文", encoding="utf-8"
    )
    with pytest.raises(SkillError, match="缺少 description"):
        registry_at(skill_root)


def test_catalog_prompt_is_metadata_only_and_cheap(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    prompt = registry.catalog_prompt()
    assert "## 可用技能" in prompt
    assert "pdf:" in prompt and "weekly-report:" in prompt
    # 目录只包含元数据，不含正文里的「填表细则」。
    assert "填表细则" not in prompt
    status = registry.status()
    assert status["full_load_tokens"] == status["catalog_tokens"] + status["all_body_tokens"]
    assert status["saving_ratio"] == round(
        1 - status["catalog_tokens"] / status["full_load_tokens"], 3
    )


# ---- 第 ② 层：正文按需加载 ----


def test_load_body_tracks_activation(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    assert registry.loaded == set()
    body = registry.load("pdf")
    assert "先运行" in body and "forms.md" in body
    assert registry.loaded == {"pdf"}
    assert registry.status()["loaded"] == ["pdf"]
    with pytest.raises(SkillError, match="未知技能"):
        registry.load("not-a-skill")


# ---- 第 ③ 层：捆绑文件与脚本 ----


def test_read_file_success_truncation_and_missing(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    result = json.loads(registry.read_file("pdf", "forms.md"))
    assert result["ok"] is True and "填表细则" in result["content"]
    assert result["truncated"] is False

    tiny = registry_at(skill_root, max_file_chars=10)
    clipped = json.loads(tiny.read_file("pdf", "forms.md"))
    assert clipped["truncated"] is True and len(clipped["content"]) == 10

    missing = json.loads(registry.read_file("pdf", "nope.md"))
    assert missing["ok"] is False and missing["error"] == "file_not_found"
    assert "forms.md" in missing["available"]


def test_list_files_gives_index_not_content(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    result = json.loads(registry.list_files("pdf"))
    assert result["files"] == ["SKILL.md", "forms.md", "scripts/extract_fields.py"]


def test_path_traversal_is_blocked_for_files_and_scripts(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    attack = json.loads(registry.read_file("pdf", "../../etc/passwd"))
    assert attack["ok"] is False and attack["error"] == "path_traversal"
    bad_script = json.loads(registry.run_script("pdf", "../SKILL.md"))
    assert bad_script["error"] == "path_traversal"

    with pytest.raises(SkillSecurityError):
        # 底层守卫直接抛异常，由上层工具转成结构化观察（第 04 章边界分层）。
        from agentlab.kernel.skills import _guard_path

        _guard_path(skill_root / "pdf", "/etc/passwd")


def test_bundled_script_is_deterministic_and_filtered(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    first = json.loads(registry.run_script("pdf", "extract_fields.py", ["na"]))
    second = json.loads(registry.run_script("pdf", "extract_fields.py", ["na"]))
    assert first == second  # 同一输入永远同一输出 = 确定性
    assert first["exit_code"] == 0 and json.loads(first["stdout"]) == {"fields": ["name"]}

    filtered = json.loads(registry.run_script("pdf", "extract_fields.py", ["amount"]))
    assert json.loads(filtered["stdout"]) == {"fields": ["amount"]}

    unsupported = json.loads(registry.run_script("pdf", "forms.md"))
    assert unsupported["error"] == "unsupported_script"
    assert "extract_fields.py" in unsupported["available"]


def test_script_timeout_is_reported_as_observation(skill_root: Path) -> None:
    (skill_root / "pdf" / "scripts" / "slow.py").write_text(
        "import time\ntime.sleep(2)\n", encoding="utf-8"
    )
    registry = registry_at(skill_root, timeout=0.1)
    result = json.loads(registry.run_script("pdf", "slow.py"))
    assert result["ok"] is False and result["error"] == "script_timeout"


# ---- 工具注册与 Loop 接入 ----


def test_build_skill_registry_uses_strict_enum_and_dispatches(skill_root: Path) -> None:
    tools = build_skill_registry(registry_at(skill_root))
    assert tools.names() == [
        "skill_load",
        "skill_read_file",
        "skill_list_files",
        "skill_run_script",
    ]
    schemas = {s["function"]["name"]: s for s in tools.schemas()}
    enum = schemas["skill_load"]["function"]["parameters"]["properties"]["skill"]["enum"]
    assert enum == ["pdf", "weekly-report"]

    # 幻觉技能名在 schema 校验阶段就被挡下（第 04 章的回调）。
    invalid = json.loads(tools.dispatch(ToolCall("c1", "skill_load", {"skill": "ghost"})))
    assert invalid["ok"] is False and invalid["error"] == "invalid_enum"

    loaded = tools.dispatch(ToolCall("c2", "skill_load", {"skill": "pdf"}))
    assert "先运行" in loaded

    scripted = json.loads(
        tools.dispatch(
            ToolCall(
                "c3",
                "skill_run_script",
                {"skill": "pdf", "script": "extract_fields.py", "args": ["email"]},
            )
        )
    )
    assert json.loads(scripted["stdout"]) == {"fields": ["email"]}


def test_skills_drive_existing_agent_loop(skill_root: Path) -> None:
    registry = registry_at(skill_root)
    events: list[str] = []
    loop = AgentLoop(
        model=SkillUseModel(),
        tools=build_skill_registry(registry),
        on_event=lambda event, payload: events.append(event),
    )
    answer = loop.run("帮我处理 PDF 表单")
    assert "已按技能流程完成" in answer
    assert "tool_result" in events
    assert registry.loaded == {"pdf"}  # 模型确实触发了第 ② 层
