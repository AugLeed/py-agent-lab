"""第 07 章：Memory Tool —— 让模型自主读写的结构化笔记（教案 7.4）。

第 06 章的 MemorySession 是「框架自动折叠摘要」；本章的 Memory Tool 是另一条线：
把记忆目录做成一组工具，由**模型自己决定**何时存、存什么、何时取。
教案原话——模型在推理过程中最清楚哪些事实重要，所以存取决策应该交给模型。

本模块包含：
    - MemoryStore      存储后端协议（Java interface / Python Protocol）
    - FileMemoryStore  文件系统实现，六个操作 + 路径穿越防护
    - build_memory_registry  把六操作注册进第 04 章的 ToolRegistry
    - memory_system_prompt   教案 7.4.2 的「先看记忆再干活」系统提示

三层解耦：模型只认工具协议 → 工具转调 MemoryStore → 后端决定存哪里。
换存储（本地文件 / Redis / 对象存储）只需换实现，模型和工具定义一行不改。

安全底线：模型给的路径是**不可信输入**，必须挡住 ../../etc/passwd 这类穿越。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agentlab.kernel.tool import ToolFn, ToolRegistry, ToolSpec, error_result, ok_result


def _guard_path(root: Path, key: str) -> Path:
    """把用户/模型给的相对路径解析成 root 内的绝对路径，挡住路径穿越。

    参数：
        root: 记忆根目录（已 resolve 过的绝对路径）
        key:  模型给的路径字符串，如 "decisions/auth.md"
    返回：
        解析后的绝对路径
    异常：
        ValueError —— 路径为空、含 NUL、或指向 root 之外

    为什么必须 resolve()："./memory/../../etc/passwd" 字符串看起来在 memory 下，
    resolve() 展开 .. 后才是真实位置。is_relative_to() 检查展开后的结果，
    符号链接逃逸也会被 resolve() 一并拆穿。

    Java 类比：Path.of(root, key).toRealPath() + startsWith(root.toRealPath())，
    这是文件类工具的标准防护套路（第 04 章 safe_read_file 的同款思路）。
    """
    if not key or "\x00" in key:
        raise ValueError("empty_or_invalid_path")
    resolved = (root / key).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("path_traversal")
    return resolved


@runtime_checkable
class MemoryStore(Protocol):
    """记忆存储协议：六个文件操作，后端无关（教案 7.4.3）。

    这是 Python 的「结构化接口」：谁有这六个方法谁就是 MemoryStore，
    不需要显式 implements。FileMemoryStore 并没有继承它，但 isinstance 成立——
    与第 06 章 ContextProvider 的写法完全一致。

    Java 里对应 public interface MemoryStore，方法签名照搬。
    """

    def view(self, path: str) -> str: ...

    def create(self, path: str, content: str) -> str: ...

    def str_replace(self, path: str, old: str, new: str) -> str: ...

    def insert(self, path: str, after_line: int, content: str) -> str: ...

    def delete(self, path: str) -> str: ...

    def rename(self, old_path: str, new_path: str) -> str: ...


class FileMemoryStore:
    """文件系统版 MemoryStore：把结构化笔记落到磁盘目录（教案 7.4.5）。

    字段：
        root: 记忆根目录，构造时建好并 resolve 成绝对路径

    每个方法都返回**结构化观察字符串**而不是抛异常——沿用第 04 章的边界原则：
    工具失败是给模型读的错误信息，不是让 Agent 崩溃的异常。
    唯一例外是路径穿越：那是安全攻击，直接抛 ValueError 由调用方决定怎么处理。
    """

    def __init__(self, root: str | Path) -> None:
        """构造存储并创建根目录。

        参数：
            root: 目录路径，如 "./memory"
        """
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def view(self, path: str) -> str:
        """读文件或列目录；路径不存在时返回空标记（教案 7.4.3 的 view）。

        参数：
            path: 相对根目录的路径；空串表示看根目录
        返回：
            {"ok": true, "type": "file"|"dir"|"missing", ...}

        为什么「不存在」不算错误：模型启动时的第一步就是 view 记忆目录，
        全新会话本来就是空的。返回 (empty) 比抛 not_found 更符合工作流。
        """
        target = _guard_path(self.root, path) if path else self.root
        if not target.exists():
            return ok_result({"type": "missing", "path": path, "content": "(empty)"})
        if target.is_dir():
            # sorted() 保证输出稳定，模型每次看到的目录顺序一致。
            entries = sorted(p.name for p in target.iterdir())
            return ok_result({"type": "dir", "path": path, "entries": entries})
        return ok_result(
            {"type": "file", "path": path, "content": target.read_text(encoding="utf-8")}
        )

    def create(self, path: str, content: str) -> str:
        """新建笔记文件；已存在则拒绝覆盖，避免误删模型写好的内容。

        参数：
            path:    相对路径，父目录不存在会自动创建
            content: 文件内容
        返回：
            成功 ok_result / 失败 error_result("already_exists")
        """
        target = _guard_path(self.root, path)
        if target.exists():
            return error_result(
                "already_exists",
                message=f"{path} 已存在；更新请用 str_replace / insert",
                path=path,
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ok_result({"path": path, "bytes": len(content.encode("utf-8"))})

    def str_replace(self, path: str, old: str, new: str) -> str:
        """精确替换一次字符串（教案 7.4.3 的 str_replace）。

        参数：
            path: 相对路径
            old:  要找的原文；必须完整匹配，找不到就报错
            new:  替换成的新文本
        返回：
            成功 ok_result / 失败 not_found 或 pattern_not_found

        为什么只替换第一次（count=1）：模型通常在改某一处具体记录，
        全局替换容易把无关的相同文本一起改掉。这是「精确 surgery」而非 sed。
        """
        target = _guard_path(self.root, path)
        if not target.is_file():
            return error_result("not_found", message=f"文件不存在: {path}", path=path)
        text = target.read_text(encoding="utf-8")
        if old not in text:
            return error_result(
                "pattern_not_found", message="未找到要替换的原文", path=path
            )
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
        return ok_result({"path": path, "replaced": True})

    def insert(self, path: str, after_line: int, content: str) -> str:
        """在指定行位置插入一行（教案 7.4.3 的 insert）。

        参数：
            path:       相对路径
            after_line: 插入位置，0 = 插到最前面，等于行数 = 追加到末尾
            content:    要插入的一行文本（自动补换行）
        返回：
            成功 ok_result / 失败 not_found 或 bad_line

        为什么用 splitlines()：它统一处理 \\n / \\r\\n 换行，
        避免不同平台写进去的文件行号对不上。
        """
        target = _guard_path(self.root, path)
        if not target.is_file():
            return error_result("not_found", message=f"文件不存在: {path}", path=path)
        lines = target.read_text(encoding="utf-8").splitlines()
        if not 0 <= after_line <= len(lines):
            return error_result(
                "bad_line",
                message=f"行号 {after_line} 超出 0..{len(lines)}",
                path=path,
            )
        lines.insert(after_line, content)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ok_result({"path": path, "line": after_line, "lines": len(lines)})

    def delete(self, path: str) -> str:
        """删除一个笔记文件（教案 7.4.3 的 delete）。

        参数：
            path: 相对路径
        返回：
            成功 ok_result / 失败 not_found

        只允许删文件不删目录：模型误删整个 memory/ 目录的代价太大，
        清空目录应由宿主程序显式执行，不暴露给模型。
        """
        target = _guard_path(self.root, path)
        if not target.is_file():
            return error_result("not_found", message=f"文件不存在: {path}", path=path)
        target.unlink()
        return ok_result({"path": path, "deleted": True})

    def rename(self, old_path: str, new_path: str) -> str:
        """重命名 / 移动笔记，目标仍需留在 root 内（教案 7.4.3 的 rename）。

        参数：
            old_path: 原相对路径
            new_path: 新相对路径
        返回：
            成功 ok_result / 失败 not_found 或 target_exists

        两端都过 _guard_path：只检查旧路径会留下「移到根目录外」的洞。
        """
        old = _guard_path(self.root, old_path)
        new = _guard_path(self.root, new_path)
        if not old.is_file():
            return error_result(
                "not_found", message=f"文件不存在: {old_path}", path=old_path
            )
        if new.exists():
            return error_result(
                "target_exists", message=f"目标已存在: {new_path}", path=new_path
            )
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
        return ok_result({"from": old_path, "to": new_path})


def _make_handler(store: FileMemoryStore, method: str) -> ToolFn:
    """把 MemoryStore 方法适配成 ToolFn（第 04 章的工具处理器签名）。

    参数：
        store:  存储实例，闭包捕获
        method: 方法名字符串，如 "str_replace"
    返回：
        符合 ToolFn 的 handler：收参数 dict，返回观察字符串

    为什么用闭包而不是 lambda：闭包里能写 try/except 兜底，
    把参数错位这类实现 bug 也变成结构化观察，而不是让 Loop 崩掉。
    Java 类比：一个绑定了 receiver 的 MethodReference。

    路径穿越抛出的 ValueError 也在这里转成错误观察——安全拦截对模型可见，
    它下次就知道不要用 ../ 了。
    """
    fn = getattr(store, method)

    def handler(args: dict[str, Any]) -> str:
        try:
            return fn(**args)  # schema 的 required 已保证键齐全，无未知字段
        except (ValueError, TypeError, OSError) as exc:
            return error_result(
                "memory_error", message=f"{method} 执行失败: {exc}", method=method
            )

    return handler


def build_memory_registry(root: str | Path) -> ToolRegistry:
    """注册六个记忆工具，产出可直接交给 AgentLoop 的注册表（教案 7.4.5）。

    参数：
        root: 记忆目录路径
    返回：
        含 memory_view / memory_create / memory_str_replace /
        memory_insert / memory_delete / memory_rename 的 ToolRegistry

    描述字段遵循第 04 章原则 2：写清「何时用 / 何时不用」。
    模型看到 description 才知道什么时候该翻笔记，而不是每轮都存一遍。
    schema 用 strict=True（ToolSpec 默认），拒绝幻觉字段。
    """
    store = FileMemoryStore(root)
    registry = ToolRegistry()

    string_path: dict[str, Any] = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "相对记忆目录的路径"}},
        "required": ["path"],
    }
    specs = [
        ToolSpec(
            name="memory_view",
            description=(
                "读取记忆笔记或列出目录。任何任务开始前先调用它看已有笔记；"
                "不要用它读项目源码（那是 read_file 的职责）。"
            ),
            parameters=string_path,
            handler=_make_handler(store, "view"),
        ),
        ToolSpec(
            name="memory_create",
            description=(
                "新建一份结构化笔记，记录跨会话要保留的发现、决策或偏好。"
                "仅在新主题时新建；更新已有笔记用 str_replace / insert。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对路径，如 decisions/auth.md"},
                    "content": {"type": "string", "description": "笔记正文"},
                },
                "required": ["path", "content"],
            },
            handler=_make_handler(store, "create"),
        ),
        ToolSpec(
            name="memory_str_replace",
            description="精确替换笔记里的一段原文，用于修正已确认发现或更新状态。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string", "description": "要替换的原文，必须完全匹配"},
                    "new": {"type": "string", "description": "新文本"},
                },
                "required": ["path", "old", "new"],
            },
            handler=_make_handler(store, "str_replace"),
        ),
        ToolSpec(
            name="memory_insert",
            description="在笔记指定行插入一行，用于追加时间线事件而不改写旧内容。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "after_line": {
                        "type": "integer",
                        "description": "插入位置：0 为开头，等于行数为末尾",
                    },
                    "content": {"type": "string"},
                },
                "required": ["path", "after_line", "content"],
            },
            handler=_make_handler(store, "insert"),
        ),
        ToolSpec(
            name="memory_delete",
            description="删除一份过期的笔记。只在确认内容已无价值时用，不可删目录。",
            parameters=string_path,
            handler=_make_handler(store, "delete"),
        ),
        ToolSpec(
            name="memory_rename",
            description="重命名或移动笔记，用于把草稿归档到 decisions/ 等目录。",
            parameters={
                "type": "object",
                "properties": {
                    "old_path": {"type": "string"},
                    "new_path": {"type": "string"},
                },
                "required": ["old_path", "new_path"],
            },
            handler=_make_handler(store, "rename"),
        ),
    ]
    for spec in specs:
        registry.register(spec)
    return registry


def memory_system_prompt() -> str:
    """生成「先看记忆再干活」的系统提示（教案 7.4.2）。

    返回：
        可直接拼进 system prompt 的中文指令

    真实 API 会自动注入类似提示；本项目手写内核，所以显式生成。
    关键句「上下文可能随时被重置」是长程任务的行为锚点：
    模型因此愿意把关键状态写出去，而不是赌它一直留在窗口里。
    """
    return "\n".join(
        [
            "你有自己的记忆目录，可以跨会话保存与读取结构化笔记。",
            "开始任何任务前，先用 memory_view 查看记忆目录；",
            "发现重要结论、架构决策或用户偏好时，用 memory_create / memory_insert 写下来。",
            "你的上下文窗口可能随时被重置，因此不要把关键事实只留在对话里。",
        ]
    )
