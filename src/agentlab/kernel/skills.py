"""第 09 章 · Skills —— 给 Agent 的「新员工入职指南」。

Skill 是一个文件夹：`SKILL.md`（指令正文）+ 可选的 `forms.md`（详细指令）
+ `scripts/`（预写确定性脚本）。核心不是格式，而是**渐进式披露**：

    ① 元数据（name + description）  启动时常驻系统提示词，每技能几十 token
    ② SKILL.md 正文                模型判断相关时才加载
    ③ 捆绑文件 / 脚本              模型按需导航、按需执行

拥有文件系统与代码执行工具的 Agent 不需要把整个技能读进窗口——
一个技能可捆绑的上下文量「实际上是无界的」（教案 9.1.2）。

与第 08 章 MCP 的分工：MCP 解决「够不着」（连接外部系统），
Skills 解决「不会做」（按你的流程做事）。两者组合 = 手 + 脑。

本章在已有 Loop 上增量包一层，前八章一行不改：
    - 元数据拼进 PromptLayer.system（第 03 章的接口）
    - 按需加载 / 读文件 / 跑脚本做成第 04 章的 ToolSpec
    - Loop 只需要正常的 tools 参数，骨架不变

Java 类比速查：
    SKILL.md frontmatter → 配置文件头（Spring 的 @ConfigurationProperties）
    SkillRegistry        → 按名字索引的 Map<String, Skill> + 懒加载缓存
    run_script()         → ProcessBuilder 白名单调用，不是 eval 任意代码
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentlab.kernel.context import estimate_tokens
from agentlab.kernel.tool import ToolRegistry, ToolSpec, error_result, ok_result

SKILL_FILENAME = "SKILL.md"
MAX_FILE_CHARS = 8_000
SCRIPT_TIMEOUT_SECONDS = 5.0


class SkillError(Exception):
    """技能包格式或引用错误（不是安全攻击，交给调用方转成观察）。"""


class SkillSecurityError(SkillError):
    """路径穿越 / 非白名单脚本等安全违规。"""


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析 SKILL.md 的 YAML frontmatter，返回 (元数据, 正文)。

    参数：
        text: SKILL.md 的完整文本
    返回：
        (key→value 的元数据字典, frontmatter 之后的正文)

    只支持 `key: value` 与缩进续行（description 常见的多行写法），
    不引入 PyYAML——教学内核保持依赖最小，够用的解析器自己写 30 行。
    真正的 YAML 还有列表/锚点/多行块标量，那是框架该做的事。

    Java 类比：读 properties 文件，遇到缩进行就当上一行的续值。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillError("SKILL.md 必须以 --- 开头的 frontmatter")

    meta: dict[str, str] = {}
    current_key: str | None = None
    index = 1
    while index < len(lines) and lines[index].strip() != "---":
        raw = lines[index]
        stripped = raw.strip()
        # 缩进续行：拼到上一个 key 的值后面，用空格隔开（等价 YAML 折叠）。
        if raw[:1] in (" ", "\t") and current_key is not None and stripped:
            meta[current_key] = f"{meta[current_key]} {stripped}".strip()
        elif stripped and not stripped.startswith("#") and ":" in stripped:
            key, _, value = stripped.partition(":")
            key = key.strip()
            # strip 两边引号：教学解析器只处理最常见的 quoted string。
            meta[key] = value.strip().strip('"').strip("'")
            current_key = key
        index += 1

    if index >= len(lines):
        raise SkillError("frontmatter 没有闭合的 ---")
    body = "\n".join(lines[index + 1 :]).strip()
    return meta, body


def _guard_path(root: Path, relative: str) -> Path:
    """把相对路径解析到 root 内部，挡住 `..` 与符号链接逃逸。

    与第 07 章 memory_tool._guard_path 同一套防护：
    `resolve()` 展开 .. 和符号链接，`is_relative_to()` 确认没跑出根目录。
    Java 类比：toRealPath() + startsWith(root)。

    异常：
        SkillSecurityError —— 空路径、绝对路径、NUL 或越界
    """
    if not relative or "\x00" in relative or Path(relative).is_absolute():
        raise SkillSecurityError("empty_or_invalid_path")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise SkillSecurityError("path_traversal")
    return resolved


@dataclass(frozen=True)
class SkillMeta:
    """技能的「第 ① 层」：启动时加载到系统提示词的元数据。

    字段：
        name:        技能名，模型靠它引用技能
        description: **触发开关**——必须写「何时用 / 何时不用」（同第 04 章工具描述）
        root:        技能目录的绝对路径
        extra:       frontmatter 里的其他字段，原样留着便于审计

    frozen=True + Path 字段：和 MCP/Context 层一样，用 replace() 生成新对象，
    不原地改配置。
    """

    name: str
    description: str
    root: Path
    extra: tuple[tuple[str, str], ...] = ()

    def catalog_line(self) -> str:
        """拼成目录中的一行，只包含名称 + 描述 + token 估算。"""
        tokens = estimate_tokens(f"{self.name}: {self.description}")
        return f"- {self.name}: {self.description}（约 {tokens} token）"


@dataclass(frozen=True)
class Skill:
    """一个完整技能包：元数据 + 正文 + 目录路径。

    `body` 是第 ② 层，`root` 下的其他文件是第 ③ 层。
    注意这里不一次性读所有文件——那会违反渐进式披露。
    """

    meta: SkillMeta
    body: str

    def relative_files(self) -> tuple[str, ...]:
        """列出技能包内所有文件的相对路径（不读内容）。"""
        root = self.meta.root
        return tuple(sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()))

    def script_names(self) -> tuple[str, ...]:
        """列出 scripts/ 下可被执行的 .py 文件（相对路径）。"""
        scripts_dir = self.meta.root / "scripts"
        if not scripts_dir.is_dir():
            return ()
        return tuple(
            str(p.relative_to(scripts_dir))
            for p in sorted(scripts_dir.rglob("*.py"))
            if p.is_file()
        )


@dataclass
class SkillRegistry:
    """技能注册表：发现、按名索引、三层加载、执行捆绑脚本。

    字段：
        skills:          技能名 → Skill
        loaded:          已展开第 ② 层的技能名集合（用来量化披露节省）
        max_file_chars:  捆绑文件读取上限，超出截断（第 04 章边界处理）
        timeout_seconds: 脚本执行超时，防止失控子进程拖死 Agent
    """

    skills: dict[str, Skill] = field(default_factory=dict)
    loaded: set[str] = field(default_factory=set)
    max_file_chars: int = MAX_FILE_CHARS
    timeout_seconds: float = SCRIPT_TIMEOUT_SECONDS

    @classmethod
    def discover(
        cls,
        root: str | Path,
        *,
        max_file_chars: int = MAX_FILE_CHARS,
        timeout: float = SCRIPT_TIMEOUT_SECONDS,
    ) -> SkillRegistry:
        """扫描目录下所有 SKILL.md，建注册表。

        参数：
            root: 技能包根目录，如 `skills/`；其下每层的 `SKILL.md` 都会被发现
        返回：
            填好 skills 的注册表（此时**没有读正文之外的任何捆绑文件**）

        重复技能名直接报错——静默覆盖会让你在几十个技能里排查半天。
        """
        root_path = Path(root).resolve()
        registry = cls(max_file_chars=max_file_chars, timeout_seconds=timeout)
        for skill_md in sorted(root_path.rglob(SKILL_FILENAME)):
            meta, body = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            name = meta.get("name") or skill_md.parent.name
            description = meta.get("description", "").strip()
            if not description:
                raise SkillError(f"{skill_md} 缺少 description——模型靠它决定是否触发技能")
            if name in registry.skills:
                raise SkillError(f"重复技能名 {name}：{skill_md}")
            extra = tuple((k, v) for k, v in meta.items() if k not in ("name", "description"))
            skill_meta = SkillMeta(name, description, skill_md.parent, extra)
            registry.skills[name] = Skill(skill_meta, body)
        return registry

    def _get(self, name: str) -> Skill:
        """按名取技能，不存在时报 SkillError（带可用名单便于排错）。"""
        skill = self.skills.get(name)
        if skill is None:
            raise SkillError(f"未知技能 {name}；可用：{sorted(self.skills)}")
        return skill

    def catalog(self) -> list[SkillMeta]:
        """第 ① 层：返回全部元数据（按名字排序，稳定前缀利于缓存）。"""
        return [self.skills[name].meta for name in sorted(self.skills)]

    def catalog_prompt(self) -> str:
        """把元数据渲染成可拼进 system prompt 的文本。

        这是三层披露最关键的一步：**常驻上下文的只有这些几十 token 的摘要**。
        正文要等模型自己判断相关、调用 skill_load 才进窗口。
        """
        lines = [
            "## 可用技能",
            "以下是已安装的技能（默认只加载元数据）。"
            "当任务相关时，调用 skill_load 加载正文；细节文件用 skill_read_file 按需读取。",
            "",
        ]
        lines.extend(meta.catalog_line() for meta in self.catalog())
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """第 ② 层：加载 SKILL.md 正文，并记为已激活。

        正文会作为工具观察进入上下文——这就是「按需」的代价所在。
        """
        skill = self._get(name)
        self.loaded.add(name)
        return f"# 技能 {name}（正文已加载）\n\n{skill.body}"

    def read_file(self, name: str, relative: str) -> str:
        """第 ③ 层：读取捆绑文件（forms.md、参考数据等），带截断与路径防护。

        返回结构化 JSON：成功含 content / truncated，失败含 error。
        """
        skill = self._get(name)
        try:
            path = _guard_path(skill.meta.root, relative)
        except SkillSecurityError as exc:
            return error_result("path_traversal", message=str(exc), skill=name, path=relative)
        if not path.is_file():
            return error_result(
                "file_not_found",
                message=f"技能 {name} 内没有 {relative}",
                available=list(skill.relative_files()),
            )
        text = path.read_text(encoding="utf-8")
        truncated = len(text) > self.max_file_chars
        return ok_result(
            {
                "skill": name,
                "path": relative,
                "content": text[: self.max_file_chars],
                "truncated": truncated,
            }
        )

    def list_files(self, name: str) -> str:
        """列出技能包里的所有文件路径（只给索引，正文按需读）。"""
        skill = self._get(name)
        return ok_result({"skill": name, "files": list(skill.relative_files())})

    def run_script(self, name: str, script: str, args: list[str] | None = None) -> str:
        """执行技能捆绑的确定性脚本（代码作为工具，而非读进上下文）。

        参数：
            name:   技能名
            script: 相对 scripts/ 的 `.py` 路径，如 `extract_fields.py`
            args:   传给脚本的字符串参数（模型可控的部分）

        安全边界（三层）：
            1. 只能执行 `scripts/` 目录内、`.py` 后缀的**预写文件**
            2. 路径经 _guard_path 防穿越；不允许绝对路径
            3. `subprocess.run` 传参数列表、`shell=False`、带超时——不拼 shell 字符串

        这正是教案 9.1.3 的「代码换确定性」：模型不读脚本、不生成排序逻辑，
        只给参数、拿结构化结果。同一输入永远同一输出。

        Java 类比：ProcessBuilder(cmd).redirectErrorStream + waitFor(timeout)。
        """
        skill = self._get(name)
        scripts_dir = skill.meta.root / "scripts"
        try:
            path = _guard_path(scripts_dir.resolve(), script)
        except SkillSecurityError as exc:
            return error_result("path_traversal", message=str(exc), skill=name, script=script)
        if path.suffix != ".py" or not path.is_file():
            return error_result(
                "unsupported_script",
                message="只允许 scripts/ 目录内已存在的 .py 文件",
                available=list(skill.script_names()),
            )
        argv = [sys.executable, str(path), *(args or [])]
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return error_result(
                "script_timeout",
                message=f"脚本超过 {self.timeout_seconds} 秒，已终止",
                skill=name,
                script=script,
            )
        return ok_result(
            {
                "skill": name,
                "script": script,
                "exit_code": completed.returncode,
                "stdout": completed.stdout.strip(),
                "stderr": completed.stderr.strip(),
            }
        )

    def status(self) -> dict[str, Any]:
        """量化渐进式披露的收益：常驻元数据 vs 全量加载正文。

        saving_ratio 对比的是「启动时只付目录成本」与「把所有技能正文
        一次性塞进窗口」——这才是渐进式披露真正省下的那部分。
        拿已加载的少量正文做分母会出现负数，教学上没有意义。
        """
        catalog_tokens = sum(estimate_tokens(m.catalog_line()) for m in self.catalog())
        all_body_tokens = sum(estimate_tokens(skill.body) for skill in self.skills.values())
        loaded_body_tokens = sum(
            estimate_tokens(self.skills[name].body) for name in self.loaded if name in self.skills
        )
        full_load_tokens = catalog_tokens + all_body_tokens
        return {
            "skills": len(self.skills),
            "loaded": sorted(self.loaded),
            "catalog_tokens": catalog_tokens,
            "loaded_body_tokens": loaded_body_tokens,
            "all_body_tokens": all_body_tokens,
            "full_load_tokens": full_load_tokens,
            "saving_ratio": round(1 - catalog_tokens / max(full_load_tokens, 1), 3),
        }


def build_skill_registry(registry: SkillRegistry) -> ToolRegistry:
    """把三层披露做成第 04 章工具，让模型自己决定何时展开哪一层。

    四个工具都带 `skill` 枚举参数——enum 由当前注册表动态生成，
    模型没法瞎编技能名（第 04 章严格 schema 的回调）。
    """
    tools = ToolRegistry()
    names = sorted(registry.skills)

    tools.register(
        ToolSpec(
            name="skill_load",
            description=(
                "加载指定技能的 SKILL.md 正文。当任务与该技能描述相关、需要按流程执行时调用；"
                "只是想知道有哪些技能时不要调用。"
            ),
            parameters={
                "type": "object",
                "properties": {"skill": {"type": "string", "enum": names}},
                "required": ["skill"],
            },
            handler=lambda args: registry.load(args["skill"]),
        )
    )
    tools.register(
        ToolSpec(
            name="skill_read_file",
            description=(
                "读取技能包内的捆绑文件（forms.md / 参考数据）。"
                "仅在正文明确指向该文件时调用；路径用相对技能目录的写法。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": names},
                    "path": {"type": "string"},
                },
                "required": ["skill", "path"],
            },
            handler=lambda args: registry.read_file(args["skill"], args["path"]),
        )
    )
    tools.register(
        ToolSpec(
            name="skill_list_files",
            description="列出技能包内所有文件路径。只在需要知道有哪些捆绑文件时调用，不返回文件内容。",
            parameters={
                "type": "object",
                "properties": {"skill": {"type": "string", "enum": names}},
                "required": ["skill"],
            },
            handler=lambda args: registry.list_files(args["skill"]),
        )
    )
    tools.register(
        ToolSpec(
            name="skill_run_script",
            description=(
                "执行技能 scripts/ 目录内的预写脚本，返回结构化结果。"
                "用于确定性的重复劳动；不要用它执行任意代码。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": names},
                    "script": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["skill", "script"],
            },
            handler=lambda args: registry.run_script(
                args["skill"], args["script"], args.get("args")
            ),
        )
    )
    return tools


def write_demo_skill_pack(root: str | Path) -> Path:
    """在临时目录里写一套示例技能包（演示与测试共用，不留垃圾在项目里）。

    返回：
        技能根目录（已包含 `pdf/` 与 `weekly-report/` 两个技能）

    pdf 技能完整演示三层：SKILL.md 正文 → forms.md 详细指令 →
    scripts/extract_fields.py 确定性脚本。
    """
    base = Path(root)
    pdf = base / "pdf"
    (pdf / "scripts").mkdir(parents=True, exist_ok=True)
    (pdf / SKILL_FILENAME).write_text(
        """---
name: pdf
description: 提取 PDF 表单字段、填写表单、合并文档。
  当用户要求处理 PDF 表单时使用。
---

# PDF 处理

1. 先运行 `scripts/extract_fields.py` 查看表单字段（无需读整个 PDF）。
2. 填写表单的详细步骤见 `forms.md`（仅在需要填表时阅读）。
""",
        encoding="utf-8",
    )
    (pdf / "forms.md").write_text(
        """# 填表细则

1. 用 extract_fields.py 拿到字段清单。
2. 逐字段核对用户提供的信息，缺失项明确列出来问用户，不要猜测。
3. 写回前先备份原文件。
""",
        encoding="utf-8",
    )
    (pdf / "scripts" / "extract_fields.py").write_text(
        """import json
import sys

fields = ["name", "email", "amount"]
filter_text = sys.argv[1] if len(sys.argv) > 1 else ""
print(json.dumps({"fields": [f for f in fields if filter_text in f]}, ensure_ascii=False))
""",
        encoding="utf-8",
    )

    weekly = base / "weekly-report"
    weekly.mkdir(parents=True, exist_ok=True)
    (weekly / SKILL_FILENAME).write_text(
        """---
name: weekly-report
description: 把散乱的工作记录整理成周报。仅当用户要求写周报或汇总本周进展时使用。
---

# 周报整理

按「完成 / 进行中 / 阻塞 / 下周计划」四段整理，每段不超过三条。
""",
        encoding="utf-8",
    )
    return base
