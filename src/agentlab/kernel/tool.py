"""第 04 章 · 工具层 —— 给 Loop 装手脚。

第 02 章把工具实现内嵌在 loop.py 里，只解决了"能调"；这一章把它独立成层，
并按教案 04 补上从"能调"到"调得好"的四件事：

1. **严格 schema**（教案 4.1）：name / description / parameters 三件套 +
   strict + additionalProperties:false + enum + default，把"幻觉工具/幻觉参数"
   压到最低。描述里写清"何时用/何时不用"——这是给非确定性智能体写的 API 文档。
2. **参数校验**（教案 4.1.2 原则 3）：handler 执行前先按 schema 校验参数，
   缺字段、多字段、类型错、枚举错都在边界拦下，并返回**可操作的错误**让模型自愈。
3. **结构化结果与边界处理**（教案 4.4）：工具返回 ok/error/truncated 等结构化
   结果；文件读取设上限并标记截断，保护上下文不被大文件灌爆。
4. **ACI 设计**（教案 4.3）：工具是"确定性系统与非确定性智能体之间的契约"，
   名称自解释、命名空间化、返回高信号信息、token 效率、错误响应也做 prompt 工程。

三个不变量不变：本层不改 Loop 骨架，只让"工具调用 → 观察回填"这一步更稳。

Java 类比：这一层 ≈ Controller 层 + Bean Validation + 统一异常处理器 +
DTO 序列化，把外部能力的入口收敛到一个可校验、可观测的边界。
"""

from __future__ import annotations

import ast
import json
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agentlab.kernel.protocol import ToolCall

# 函数是一等公民：类型别名给函数签名起名字（对标 Java 的 Function 接口）。
# Callable[[参数...], 返回]：外层方括号里是参数类型列表，第二个是返回类型。
# ToolFn：工具处理器 —— 收参数字典，返回观察字符串。
ToolFn = Callable[[dict[str, Any]], str]


def _json_result(payload: dict[str, Any]) -> str:
    """把结构化结果序列化成观察字符串。

    参数：
        payload: 任意结构化结果（通常含 ok / error / data 等字段）
    返回：
        JSON 字符串，作为 role="tool" 消息的 content

    为什么用 JSON：模型读 JSON 比读自由文本更稳定，字段含义明确（教案 4.4）。
    ensure_ascii=False 保留中文（第 01 章讲 json.dumps 时说过，Python 默认会转义）。

    Java 类比：objectMapper.writeValueAsString(map)。
    """
    return json.dumps(payload, ensure_ascii=False)


def ok_result(data: dict[str, Any], **extra: Any) -> str:
    """构造成功结果：{"ok": True, ...data, ...extra}。

    参数：
        data:   业务数据，会被展开进顶层（如 {"time": "..."}）
        **extra: 附加元信息，如 truncated=True（收集成 dict，第 02 章 EventHook 用过）
    返回：
        JSON 字符串

    为什么统一 ok 字段：模型只需看一个布尔就知道工具成败，不必解析自然语言。
    """
    return _json_result({"ok": True, **data, **extra})


def error_result(error: str, message: str = "", **hint: Any) -> str:
    """构造失败结果：{"ok": False, "error": ..., "message": ..., ...hint}。

    参数：
        error:   机器可读的错误码，如 "not_found" / "missing_arguments"
        message: 人类可读的中文描述，便于日志与向后兼容（第 02 章的观察文本）
        **hint:  可操作的改进建议（教案 4.3.2 原则 4：错误响应也要 prompt 工程）

    返回：
        JSON 字符串

    为什么同时留 error 和 message：模型读 error 码精确判断，人读 message 快速定位；
    两者都在同一份观察里，不增加额外的日志通道。

    为什么带 hint：只说"参数错误"会让模型瞎猜；说"expression 字段缺失，
    示例 (1+2)*3"它就能一次改对，省掉级联重试。
    """
    return _json_result({"ok": False, "error": error, "message": message, **hint})


@dataclass(frozen=True)
class ToolSpec:
    """工具规格：元数据 + 严格 schema + 处理函数。

    一个"工具"在数据上就是四件事：叫什么、何时用、参数长什么样、怎么执行。
    frozen=True 让实例不可变且可哈希（≈ Java record），适合当配置数据。

    字段：
        name:        工具名，模型按这个名字发起调用，也是注册表 key
        description: 给模型看的说明——必须写"何时用/何时不用"（教案 4.1.2 原则 2）
        parameters:  JSON Schema 参数定义，含 required / enum / 类型描述
        handler:     真正执行的函数，签名必须符合 ToolFn
        strict:      是否启用严格模式；True 时输出 additionalProperties:false
                     （教案 4.1.2 原则 4，对应 OpenAI Structured Outputs 的 strict）

    教学取舍：strict 设为 True 但**校验由本层自己做**（见 ToolRegistry._validate），
    因为 Mock 模型不走服务端解码层。真实 OpenAI strict 模式由 API 强制，
    这里手写一遍，正好看懂"严格"到底意味着什么。
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolFn
    strict: bool = True

    def as_schema(self) -> dict[str, Any]:
        """转成 OpenAI Chat Completions 协议要求的工具 schema。

        返回：
            {"type": "function", "function": {name, description, strict, parameters}}

        为什么套两层 type + function：这是 Chat Completions 的历史格式；
        Responses API 是扁平的（name/description 直接在顶层）。两种都在教案 4.1 里，
        本项目的 model.py 走 Chat Completions，所以沿用两层格式。

        为什么强制 additionalProperties:False：不写时模型可能塞进幻觉字段
        （如 get_time 传 {"format": "xxx"}），服务端严格模式会直接拒绝。
        """
        params = dict(self.parameters)  # 浅拷贝，避免修改原 spec 的字典
        if self.strict:
            params["additionalProperties"] = False
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "strict": self.strict,
                "parameters": params,
            },
        }


@dataclass
class ToolRegistry:
    """工具注册表：按名字存工具，负责校验、安全分派、错误自愈。

    Java 类比：Map<String, ToolSpec> + Bean Validation + Controller 统一异常处理器。
    关键设计：dispatch 永远返回字符串，绝不向上抛异常——工具的失败是"观察"，
    不是"程序崩溃"。模型读到结构化错误后有机会换工具或改参数（自愈）。

    字段：
        _tools: 名字 → 规格的映射；下划线开头是 Python 的"内部用"约定（非真 private）
    """

    _tools: dict[str, ToolSpec] = field(default_factory=dict)
    # 为什么 field(default_factory=dict) 而不是 = {}：后者在定义时只建一次，
    # 所有实例共享同一个字典（Java 字段初始化在 new 时执行，Python 不是）。

    def register(self, spec: ToolSpec) -> None:
        """注册一个工具，同名会被后者覆盖。

        参数：
            spec: 工具规格
        返回：
            None（≈ Java void）

        为什么要覆盖而不是报错：便于调用方用更优的实现替换默认工具，
        符合"开箱即跑、按需增强"的项目风格。
        """
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        """列出已注册的工具名，便于命名空间检查与调试。

        返回：
            工具名列表（dict 保持插入顺序，Python 3.7+ 的语言保证）

        Java 类比：new ArrayList<>(map.keySet())，但顺序稳定。
        教案 4.3.2 原则 2 建议按服务/资源加前缀分组，这个方法让前缀一目了然。
        """
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """导出全部工具的 schema，交给模型当"工具清单"。

        返回：
            每个 spec 的 as_schema() 结果组成的列表

        列表推导式 = Java Stream 的 map().toList()。每次调用都重新生成，
        保证给模型的永远是最新的注册表内容。
        """
        return [spec.as_schema() for spec in self._tools.values()]

    def dispatch(self, call: ToolCall) -> str:
        """执行一个工具调用，把校验错误、执行异常都转成结构化观察。

        参数：
            call: 模型发来的工具调用，含 name 和 arguments
        返回：
            观察字符串；任何失败都返回 {"ok": false, "error": ...} 而非抛异常

        执行顺序：未知工具 → 参数校验 → handler → 异常兜底。
        这道顺序就是"边界"的完整含义：进入业务代码前把所有坏情况拦住。

        Java 类比：Controller 的 @Valid 校验 + @ControllerAdvice 统一异常处理，
        错误变成 ResponseBody 而不是 500。
        """
        spec = self._tools.get(call.name)  # dict.get 缺键返回 None，不抛 KeyError
        if spec is None:
            # 可操作提示：列出真实可用的名字，模型下次就能改对（教案 4.3.2 原则 4）。
            return error_result(
                "unknown_tool",
                message=f"未知工具 {call.name}",
                name=call.name,
                available=self.names(),
                hint="请使用 available 中列出的工具名",
            )

        invalid = self._validate(spec, call.arguments)
        if invalid is not None:
            return invalid

        try:
            return spec.handler(call.arguments)
        except Exception as exc:  # noqa: BLE001 - 边界处兜住所有异常，转成观察
            # 不 re-raise：异常上抛会终止整个 Loop；模型需要看到错误才能自愈。
            # BLE001 是 ruff 的"不要捕获过宽异常"规则，这里有意豁免。
            return error_result(
                "tool_failed",
                message=f"工具 {call.name} 执行失败：{exc}",
                name=call.name,
                hint=str(exc),
            )

    def _validate(self, spec: ToolSpec, args: dict[str, Any]) -> str | None:
        """按 schema 校验参数，返回 None 表示通过，否则返回结构化错误观察。

        参数：
            spec: 目标工具规格（用它的 parameters 当校验规则）
            args: 模型给出的参数字典
        返回：
            None 或 JSON 错误字符串

        校验四类问题（教案 4.1.2 原则 3 + 4）：
            1. required 字段缺失
            2. additionalProperties:false 时多出未知字段
            3. 类型不匹配（string/integer/number/boolean/array/object）
            4. enum 值不在允许集合内

        Java 类比：@NotNull / @Size / @Pattern 注解 + Validator.validate()，
        区别是这里手写规则、错误信息直接面向模型而非人类用户。
        """
        params = spec.parameters
        properties: dict[str, Any] = params.get("properties", {})
        required: list[str] = params.get("required", [])

        # 1) 必填字段：用列表推导式收集所有缺失项，一次报全，不让模型逐个试错。
        missing = [key for key in required if key not in args]
        if missing:
            return error_result(
                "missing_arguments",
                missing=missing,
                expected=required,
                hint=f"请补充这些字段后重试。工具说明：{spec.description}",
            )

        # 2) 未知字段：strict 模式下多传一个字段也不允许（防幻觉参数）。
        # 注意看 spec.strict 而不是 params["additionalProperties"]——后者是
        # as_schema() 导出时才加的，spec.parameters 本身不一定有这个键。
        if spec.strict:
            unknown = [key for key in args if key not in properties]
            if unknown:
                return error_result(
                    "unexpected_arguments",
                    unexpected=unknown,
                    allowed=list(properties),
                    hint="请只传 allowed 中列出的字段",
                )

        # 3) 类型 + 4) 枚举：逐字段检查声明。
        # JSON Schema 类型 → Python 类型的映射表（用查表代替 if-else，同 ast 白名单思路）。
        type_map: dict[str, type | tuple[type, ...]] = {
            "string": str,
            "integer": int,
            "number": (int, float),  # JSON number 涵盖整数和浮点
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        for key, value in args.items():
            declaration = properties.get(key)
            if declaration is None:
                continue
            expected = type_map.get(declaration.get("type", ""))
            if expected is not None:
                # bool 是 int 的子类，integer 校验要显式排除 True/False。
                is_bool_as_int = expected is int and isinstance(value, bool)
                if not isinstance(value, expected) or is_bool_as_int:
                    return error_result(
                        "wrong_type",
                        argument=key,
                        expected=declaration["type"],
                        actual=type(value).__name__,
                        hint=f"请把 {key} 改成 {declaration['type']} 类型",
                    )
            allowed_values = declaration.get("enum")
            if allowed_values is not None and value not in allowed_values:
                return error_result(
                    "invalid_enum",
                    argument=key,
                    allowed=allowed_values,
                    hint=f"{key} 只能取 allowed 中的值",
                )
        return None


# ---- 工具实现：从 loop.py 迁来，并按教案 04 强化 ----

# 运算符白名单：dict[节点类型, 运算符函数]。
# 为什么不用裸 eval()：eval 能执行任意代码（__import__ 等），而参数来自模型输出，
# 必须用白名单把"能做的事"缩到四则运算（fail closed，教案 4.1 安全原则）。
_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    """递归求值一个 AST 节点，只认数字和四则运算。

    参数：
        node: ast.parse 产出的语法树节点
    返回：
        计算结果（统一转成 float）

    Java 类比：手写一个极小的表达式解释器——每种节点类型一个分支，
    不认识的节点一律拒绝。递归终止条件是 ast.Constant（数字字面量）。
    """
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)  # 最外层包装，取里面真正的表达式
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        # 从白名单查表取函数，对左右子树分别递归求值。
        return _BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"不支持的表达式节点：{type(node).__name__}")


def calculate(args: dict[str, Any]) -> str:
    """计算器工具：解析并求值四则运算表达式。

    参数：
        args: 必须含 "expression" 键，如 "(1+2)*3"（required 校验在 Registry 里做）
    返回：
        结果字符串；失败返回 "计算失败：..." 而不是抛异常

    符合 ToolFn 签名。工具自己先兜住业务错误，信息比 dispatch 的通用兜底更贴切。
    """
    expression = str(args.get("expression", ""))
    try:
        value = _eval_node(ast.parse(expression, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return f"计算失败：{exc}"
    return f"{value:g}"  # :g 让 9.0 显示成 9，避免科学计数法


def get_time(args: dict[str, Any]) -> str:
    """时间工具：返回当前日期时间。

    参数：
        args: 留着不用，但必须声明，否则不符合 ToolFn 签名
    返回：
        格式化后的当前时间字符串
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


MAX_FILE_CHARS = 8000


def safe_read_file(args: dict[str, Any]) -> str:
    """带边界处理的文件读取（教案 4.4 的实战例子）。

    参数：
        args: 含 "path" 键，文件路径字符串；可选 "max_chars" 覆盖默认上限
    返回：
        结构化 JSON：成功含 ok/content/truncated/bytes，失败含 ok/error

    三个工程点：
        1. 边界保护：最多读 MAX_FILE_CHARS 字符，避免大文件灌爆上下文窗口
        2. 显式标记：truncated=True 告诉模型"后面还有内容"，可决定要不要分段读
        3. 错误自愈：文件不存在返回 not_found + 实际路径，模型能换路径重试

    安全提醒：本工具允许读任意路径，教学演示用。生产环境必须加白名单目录，
    否则模型可能读到密钥文件——这也是"工具是新型软件"的风险面。

    Java 类比：带 try/catch 和截断策略的 Files.readString 包装器。
    """
    path = str(args.get("path", ""))
    limit = int(args.get("max_chars", MAX_FILE_CHARS))
    try:
        target = Path(path)
        if not target.exists():
            return error_result("not_found", path=path, hint="请确认路径后重试")
        if not target.is_file():
            return error_result("not_a_file", path=path, hint="请指向一个文件")
        size = target.stat().st_size
        # errors="ignore"：跳过非 UTF-8 字节，避免二进制文件直接抛异常。
        content = target.read_text(encoding="utf-8", errors="ignore")[:limit]
        return ok_result(
            {"path": path, "content": content},
            truncated=size > limit,
            bytes=size,
        )
    except Exception as exc:  # noqa: BLE001 - 边界处兜住，转成结构化观察
        return error_result("read_failed", path=path, hint=str(exc))


def think(args: dict[str, Any]) -> str:
    """暂停键工具（教案 4.3.4）：给模型一个"停下来组织思路"的动作。

    参数：
        args: 可含 "note" 键，模型写下的思考要点
    返回：
        确认收到，几乎不占 token

    为什么有用：多步工具链里模型有时缺的不是能力，而是"先整理已知信息"的机会。
    调一次 think 相当于在人脑里说"等一下，我先捋一捋"，能减少冲动调用。

    Java 类比：一个 no-op 的 hook 方法，副作用是让调用方自己产生结构化输出。
    """
    note = str(args.get("note", ""))
    return ok_result({"acknowledged": True, "note_length": len(note)})


def build_default_registry() -> ToolRegistry:
    """工厂：造装好两个演示工具的注册表（保持第 02/03 章行为不变）。

    返回：
        含 get_time 和 calculator 的 ToolRegistry

    描述写法示范（教案 4.1.2 原则 2）：不只说"是什么"，还说"何时用/何时不用"。
    schema 示范（原则 3/4）：required + enum + additionalProperties:false。
    """
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="get_time",
            description=(
                "获取当前日期和时间。仅在用户询问现在几点、今天日期等实时时间问题时调用；"
                "不要用于计算题或与时间无关的提问。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=get_time,
        )
    )
    registry.register(
        ToolSpec(
            name="calculator",
            description=(
                "计算四则运算表达式（加减乘除与括号）。仅在用户需要算术计算时调用；"
                "不要用于时间查询或非数学问题。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "合法的四则运算表达式，如 (1+2)*3",
                    }
                },
                "required": ["expression"],
            },
            handler=calculate,
        )
    )
    return registry


def build_file_registry() -> ToolRegistry:
    """工厂：造文件处理工具集（教案 4.4），演示边界处理与错误自愈。

    返回：
        含 read_file 和 think 的 ToolRegistry

    命名空间化（教案 4.3.2 原则 2）：工具名用 file_ 前缀分组，
    将来接入多个 MCP server 时不会和别的 read_file 撞名。
    """
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="file_read",
            description=(
                "读取文本文件，返回带 ok/truncated 的结构化结果。仅在用户明确要求"
                "查看某个文件内容时调用；不要用它猜测未读取的内容。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "要读取的文件路径"},
                    "max_chars": {
                        "type": "integer",
                        "description": "最多读取的字符数，默认 8000",
                        "default": MAX_FILE_CHARS,
                    },
                },
                "required": ["path"],
            },
            handler=safe_read_file,
        )
    )
    registry.register(
        ToolSpec(
            name="think",
            description=(
                "记录思考要点并暂停一步。当任务需要多步工具调用、需要先整理已知信息时"
                "调用；简单问题不要用，以免浪费轮次。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "要整理的思考要点"}
                },
                "required": ["note"],
            },
            handler=think,
        )
    )
    return registry


def build_support_registry() -> ToolRegistry:
    """工厂：客服场景的多工具编排（教案 4.2），演示 enum 约束与"何时用"。

    返回：
        含 support_query_order / support_refund / support_escalate 的注册表

    三个要点：
        1. 命名空间：support_ 前缀把客服工具归成一组（教案 4.3.2 原则 2）
        2. enum 约束：refund_reason 只能取三个值，避免模型幻觉枚举（教案 4.2 Java 示例）
        3. 描述写清触发条件："仅当用户明确要求退款且已确认订单号"——减少误调用

    Java 类比：一个按领域分组的 Controller，参数用 enum 而非裸 String。
    """
    registry = ToolRegistry()

    def query_order(args: dict[str, Any]) -> str:
        return ok_result(
            {
                "order_id": args["order_id"],
                "status": "shipped",
                "eta": "2 days",
            }
        )

    def refund(args: dict[str, Any]) -> str:
        return ok_result(
            {
                "order_id": args["order_id"],
                "refunded": True,
                "reason": args["refund_reason"],
            }
        )

    def escalate(args: dict[str, Any]) -> str:
        return ok_result({"escalated": True, "ticket": "T-1001", "reason": args["reason"]})

    registry.register(
        ToolSpec(
            name="support_query_order",
            description=(
                "查询订单状态。仅当用户提供订单号并询问物流或状态时调用；"
                "不要用于退款或投诉处理。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号，如 O12345"}
                },
                "required": ["order_id"],
            },
            handler=query_order,
        )
    )
    registry.register(
        ToolSpec(
            name="support_refund",
            description=(
                "发起退款。仅当用户明确要求退款且已确认订单号时调用；"
                "订单号未知时先查询或直接转人工。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "已确认的订单号"},
                    "refund_reason": {
                        "type": "string",
                        "enum": ["wrong_item", "damaged", "changed_mind"],
                        "description": "退款原因，只能取枚举值之一",
                    },
                },
                "required": ["order_id", "refund_reason"],
            },
            handler=refund,
        )
    )
    registry.register(
        ToolSpec(
            name="support_escalate",
            description=(
                "转人工客服。当用户情绪激烈、或问题无法自动解决时调用；"
                "能自动处理的订单查询与退款不要转人工。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "转人工的原因"}
                },
                "required": ["reason"],
            },
            handler=escalate,
        )
    )
    return registry
