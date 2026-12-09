"""第 10 章 · 子代理与多智能体 —— 架构层的上下文隔离。

前九章都在"一个窗口"里做文章：裁剪、摘要、外部笔记。这一章换个思路——
**把独立的工作隔离进各自的窗口**，主 Agent 只看精炼结论（教案 10.1.1）。

两笔账要一起算（教案 10.0）：性能 +90.2%，token ×15。所以子代理不是免费并行，
而是"用钱和延迟换质量"的架构决策。

本模块包含两条主线：
    1. 子代理内核：SubagentSpec / SubagentRunner（spawn / fork / run_many）
       —— 独立 system、独立工具集、独立历史，只回传摘要；递归深度与并发上限双保险。
    2. Harness 跨窗口续作：FeatureList / ProgressLog / HarnessSession
       —— 把"工作状态"显式化为文件（JSON 功能清单 + 进度日志），对抗一次性做完与过早宣布胜利。

关键设计：**不改 Loop 一行**。spawn 用现成的 PromptLayer 建独立窗口；
fork 把父窗口的消息快照塞进 PromptLayer.examples（静态前缀），天然继承又可分叉。
Java 类比：ExecutorService + CompletableFuture 编排，每个任务有自己的栈帧，
只把 Future.get() 的结果交回主线程；Harness 则是 CI 的 build metadata + changelog。
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agentlab.kernel.context import messages_tokens
from agentlab.kernel.loop import AgentLoop
from agentlab.kernel.model import ChatModel
from agentlab.kernel.prompt import PromptLayer
from agentlab.kernel.protocol import Message
from agentlab.kernel.tool import ToolRegistry, ToolSpec, error_result, ok_result

# 默认并发度 3（教案 10.4 的推荐值）：再多并不更快，反而放大 token 账单。
MAX_CONCURRENT = 3
# 默认递归深度 2：主 Agent → 子代理 → 孙代理，到第三层就挡住。
MAX_DEPTH = 2
# 回传摘要的上限（教案 10.1.3：子代理可花数万 token 探索，只回 1000–2000 token 结论）。
MAX_SUMMARY_CHARS = 2000

# 事件回调沿用第 02 章的形状：事件名 + 载荷字典 → None。
EventHook = Callable[[str, dict[str, Any]], None]


class SubagentError(Exception):
    """子代理相关的可预期失败（递归超限、配额不足等）。

    为什么不直接抛 ValueError：调用方（委派工具）要能区分"子代理框架拒绝"
    与"业务参数错"，前者是可操作的调度错误，后者要退回模型改参数。
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


class RecursionLimitError(SubagentError):
    """递归派生超过深度上限——防止子代理再生子代理直到资源耗尽。"""

    def __init__(self, depth: int, max_depth: int) -> None:
        super().__init__(
            "recursion_limit",
            f"派生深度 {depth} 超过上限 {max_depth}；请在当前窗口内完成，不要再拆分",
        )


def condense(text: str, max_chars: int = MAX_SUMMARY_CHARS) -> tuple[str, bool]:
    """把长输出压到上限内，返回（文本, 是否被截断）。

    参数：
        text:      原始输出（通常是子代理的最终回答）
        max_chars: 字符上限
    返回：
        (摘要, truncated)。truncated=True 告诉调用方"还有内容没回传"，
        对应教案 10.1.3 的预算纪律——宁可少带，不让主窗口被中间产物灌爆。

    为什么返回二元组而不是只截断：调用方要能据此决定"要不要换个更窄的任务重派"。
    Java 类比：TruncatingWriter + boolean hasMore。
    """
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars].rstrip() + " …（已截断）", True


@dataclass(frozen=True)
class SubagentSpec:
    """子代理规格：一张"委派四件套"的配置卡（教案 10.1.5）。

    四件套都落在字段里，避免主 Agent 给出"研究半导体短缺"这种模糊指令：
        name:          子代理身份，也是委派工具名的一部分（delegate_<name>）
        system:        明确目标 + 输出格式 + 工具来源 + 任务边界，写进独立 system prompt
        tools:         该子代理**自己的**工具集（能力收窄：只看得见该看的）
        max_steps:     步数保险丝；子代理通常比主 Agent 短，防止跑飞
        max_summary_chars: 回传摘要上限

    注意 frozen=True 是**浅冻结**：tools 是可变对象，字段本身不能换，但注册表内容
    仍可修改（第 06 章讲 dataclass frozen 时踩过的坑）。这里刻意共享注册表引用——
    工具定义是静态配置，共享能省内存；要真正隔离请在构造时传各自的副本。
    """

    name: str
    system: str
    tools: ToolRegistry
    max_steps: int = 6
    max_summary_chars: int = MAX_SUMMARY_CHARS

    def build_prompt(self, *, inherited: Sequence[Message] = ()) -> PromptLayer:
        """按规格造一份提示词层——这就是"独立上下文"的落点。

        参数：
            inherited: 父窗口的消息快照。空 = spawn（全新窗口）；非空 = fork（继承快照）
        返回：
            PromptLayer。build_messages(goal) 会产出 [system, ...inherited, user]，
            前半段是静态前缀（可命中缓存），只有最后一条 user 是本子任务。

        为什么 fork 用 examples 承载继承消息：PromptLayer.examples 本来就是
        "放在 system 之后、user 之前"的固定消息序列，语义正好对上父窗口快照。
        这样 Loop 一行不用改，也实现了"复制一份而非共享引用"——
        子窗口往自己的 history 里 append，父窗口的列表纹丝不动。
        """
        return PromptLayer(system=self.system, examples=tuple(inherited))


@dataclass(frozen=True)
class SubagentResult:
    """子代理回传给主 Agent 的**唯一**产物（教案 10.1.3 的 1000–2000 token 摘要）。

    字段：
        name:      哪个子代理干的
        summary:   精炼结论；子代理的完整 history 永不出现在这里（隔离的核心）
        steps:     实际用了几步（估算成本用）
        tokens:    主窗口因这次委派新增的 token = 摘要长度（不是子代理烧掉的总量）
        depth:     派生层级，便于日志追踪
        truncated: 摘要是否被 condense 截断
        error:     失败时的错误码；非 None 时 summary 是可操作的失败说明
    """

    name: str
    summary: str
    steps: int
    tokens: int
    depth: int
    truncated: bool = False
    error: str | None = None


@dataclass
class SubagentRunner:
    """子代理编排器：派生、限额、并发、只回摘要。

    Java 类比：一个带线程池和调用深度守卫的 ExecutorService。
        spawn/fork ≈ submit(Callable)，run_many ≈ invokeAll + 并发度限制。

    字段：
        model:          所有子代理共用的大脑；实现必须是线程安全的（Mock 与手写客户端都是）
        max_concurrent: 同时跑几个子代理，配平吞吐与 token 账单
        max_depth:      派生深度上限，防"子代理再生子代理"无限套娃
        on_event:       事件回调；并发时由调用方保证线程安全（如简单 append 需加锁）
        _active/_peak:  并发计数与峰值，仅用于观测（下划线 = 内部字段）
        _lock:          保护计数器的互斥锁（≈ Java synchronized）
    """

    model: ChatModel
    max_concurrent: int = MAX_CONCURRENT
    max_depth: int = MAX_DEPTH
    on_event: EventHook | None = None
    _active: int = field(default=0, init=False, repr=False)
    _peak: int = field(default=0, init=False, repr=False)
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False)

    def _emit(self, event: str, **payload: Any) -> None:
        """发事件给订阅者；没有订阅者就是空操作（第 02 章同款写法）。"""
        if self.on_event is not None:
            self.on_event(event, payload)

    def _enter(self) -> None:
        """进入一个子代理：并发计数 +1，并记录峰值（在锁内更新，线程安全）。"""
        with self._lock:
            self._active += 1
            self._peak = max(self._peak, self._active)

    def _leave(self) -> None:
        """离开一个子代理：并发计数 -1。用 try/finally 保证异常时也归还配额。"""
        with self._lock:
            self._active -= 1

    @property
    def peak_concurrency(self) -> int:
        """观测用：至今达到的最大并发数，验证 max_concurrent 真的生效。"""
        with self._lock:
            return self._peak

    def _run_child(
        self,
        spec: SubagentSpec,
        task: str,
        *,
        inherited: Sequence[Message],
        depth: int,
    ) -> SubagentResult:
        """spawn 与 fork 共用的内核：建独立 Loop → 跑 → 只回摘要。

        参数：
            spec:      子代理规格（system + 工具集 + 步数上限）
            task:      本子任务，**明确目标与输出格式**由主 Agent 写在这里
            inherited: 父窗口快照；空元组即全新窗口
            depth:     当前派生层级，用于递归防护
        返回：
            SubagentResult。注意完整 history 是本地局部变量，函数返回即销毁——
            主 Agent 永远看不到子代理的工具往返，这正是"上下文隔离"。
        """
        if depth >= self.max_depth:
            self._emit("subagent_rejected", name=spec.name, depth=depth, reason="recursion_limit")
            raise RecursionLimitError(depth, self.max_depth)

        steps = 0
        child_events: list[str] = []

        def hook(event: str, payload: dict[str, Any]) -> None:
            """子代理事件钩子：本地计数，同时转发给 runner 的订阅者。"""
            nonlocal steps
            if event == "model_response":
                steps = int(payload.get("step", 0))
            child_events.append(event)
            self._emit(event, **{"name": spec.name, "depth": depth, **payload})

        prompt = spec.build_prompt(inherited=inherited)
        loop = AgentLoop(
            model=self.model,
            tools=spec.tools,
            max_steps=spec.max_steps,
            on_event=hook,
            prompt=prompt,
        )
        # fork 时统计父快照的 token：教学上要看清"继承上下文"是要付费的，
        # spawn 这里恒为 0（全新窗口）。用第 05 章的 messages_tokens 复用同一套估算。
        inherited_tokens = messages_tokens(inherited) if inherited else 0
        self._emit(
            "subagent_started",
            name=spec.name,
            depth=depth,
            task=task,
            inherited_tokens=inherited_tokens,
        )
        self._enter()
        try:
            answer = loop.run(task)
        except Exception as exc:  # noqa: BLE001 - 子代理失败要变成可观察结果，不能炸主循环
            self._emit("subagent_failed", name=spec.name, depth=depth, error=str(exc))
            return SubagentResult(
                name=spec.name,
                summary=str(exc),
                steps=steps,
                tokens=0,
                depth=depth,
                error="child_failed",
            )
        finally:
            self._leave()

        summary, truncated = condense(answer, spec.max_summary_chars)
        result = SubagentResult(
            name=spec.name,
            summary=summary,
            steps=steps,
            tokens=len(summary),  # 主窗口新增的成本 = 摘要，不是子代理烧掉的总量
            depth=depth,
            truncated=truncated,
        )
        self._emit(
            "subagent_done",
            name=spec.name,
            depth=depth,
            steps=steps,
            summary_chars=result.tokens,
            truncated=truncated,
        )
        return result

    def spawn(self, spec: SubagentSpec, task: str, *, depth: int = 0) -> SubagentResult:
        """派生一个**全新窗口**的子代理（spawn）。

        参数：
            spec:  子代理规格
            task:  明确目标/输出格式/工具边界的任务描述（委派四件套）
            depth: 当前派生层级；由递归中的子代理自行传入，主调方通常留默认 0
        返回：
            只含摘要的 SubagentResult

        与 fork 的区别：不继承父窗口任何消息，连"之前聊过什么"都不知道——
        适合完全独立、可独立收敛的子任务（大量并行调研）。
        """
        return self._run_child(spec, task, inherited=(), depth=depth)

    def fork(
        self,
        spec: SubagentSpec,
        task: str,
        *,
        inherited: Sequence[Message],
        depth: int = 0,
    ) -> SubagentResult:
        """派生一个**继承父窗口快照**的子代理（fork）。

        参数：
            inherited: 父窗口消息快照；会被转成 tuple 复制，父子历史从此分道扬镳
            其余同 spawn
        返回：
            只含摘要的 SubagentResult

        适用场景：子任务依赖前文语境（"接着上面的分析，深入查 B 方案"）。
        代价是父窗口的无关信息也进了子窗口——这正是"快照"而非"精选"，
        所以 fork 的窗口通常比 spawn 更贵，要谨慎使用。
        """
        return self._run_child(spec, task, inherited=inherited, depth=depth)

    def run_many(
        self,
        jobs: Sequence[tuple[SubagentSpec, str]],
        *,
        max_concurrent: int | None = None,
    ) -> list[SubagentResult]:
        """并行派发多个子任务，受并发上限约束，结果按输入顺序返回。

        参数：
            jobs: [(子代理规格, 任务描述), ...]，每项是一次独立委派
            max_concurrent: 本次调用的并发上限；None 用 runner 默认值
        返回：
            与 jobs 一一对应的结果列表（顺序稳定，便于汇总）

        为什么用 ThreadPoolExecutor 而不是逐个跑：教案 10.4 说并行研究能把时间缩短 90%；
        I/O 密集（等模型返回）的任务用线程就够了，不必上 asyncio 重写所有接口。
        executor.map 保证结果顺序与输入一致——子代理完成先后无关紧要，汇总要可复现。

        线程安全提醒：model 与 on_event 会被多个线程同时调用。本项目两个模型实现
        都无共享可变状态，演示回调只做打印；生产里请给回调加锁或换成线程安全队列。
        """
        workers = self.max_concurrent if max_concurrent is None else max_concurrent
        if workers < 1:
            raise SubagentError("bad_concurrency", "max_concurrent 必须 >= 1")
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # 用 lambda 拆元组：pool.map 只接受单参数可调用对象。
            return list(pool.map(lambda job: self.spawn(job[0], job[1]), jobs))


def build_delegation_registry(
    runner: SubagentRunner, specs: Sequence[SubagentSpec]
) -> ToolRegistry:
    """把每个子代理注册成主 Agent 可调用的委派工具（handoff 的最小实现）。

    参数：
        runner: 编排器（持有模型与并发配置）
        specs:  可委派的子代理清单
    返回：
        ToolRegistry：工具名形如 delegate_researcher

    为什么做成工具而不是直接 Python 调用：这样"要不要委派、派给谁"由**模型决定**，
    与主 Agent 用其他工具的路径完全一致（第 04 章的严格 schema + 校验 + 错误自愈）。
    工具描述里写明"何时用/何时不用"，正是教案 4.1.2 与 10.1.5 的交叉落地。

    闭包陷阱：for 循环里定义 handler 会 late-bind 到最后一个 spec，
    用默认参数 `_spec=spec` 把当次迭代的值绑住——Python 高频坑，Java lambda 没有。
    """
    registry = ToolRegistry()
    names = sorted(spec.name for spec in specs)
    for spec in specs:

        def handler(args: dict[str, Any], _spec: SubagentSpec = spec) -> str:
            """一次委派：参数校验 → spawn → 把摘要转成结构化观察。"""
            task = str(args.get("task", "")).strip()
            if not task:
                return error_result(
                    "missing_task",
                    "task 不能为空；请写明目标、输出格式、工具来源与任务边界",
                    available=names,
                )
            try:
                result = runner.spawn(_spec, task)
            except SubagentError as exc:
                return error_result(exc.code, exc.message, agent=_spec.name)
            if result.error is not None:
                return error_result(result.error, result.summary, agent=_spec.name)
            return ok_result(
                {
                    "agent": result.name,
                    "summary": result.summary,
                    "steps": result.steps,
                    "depth": result.depth,
                },
                truncated=result.truncated,
            )

        registry.register(
            ToolSpec(
                name=f"delegate_{spec.name}",
                description=(
                    f"把可独立收敛的子任务交给 {spec.name} 子代理，在独立上下文中完成，"
                    f"只回传精炼摘要。用于并行调研/分析；"
                    f"需要频繁与主会话同步的紧密协作不要用。"
                    f"task 必须写清目标、输出格式、可用工具与任务边界。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "明确的子任务描述"}
                    },
                    "required": ["task"],
                },
                handler=handler,
            )
        )
    return registry


# ---- Harness：跨窗口续作（教案 10.2） ----

FEATURE_LIST_VERSION = 1


@dataclass(frozen=True)
class Feature:
    """功能清单里的一项（教案 10.2.3：用 JSON，不用 Markdown）。

    字段：
        id:          稳定标识（如 F1），commit 与进度日志都引用它
        description: 可验证的描述，不是"做得好一点"这种模糊措辞
        passes:      唯一允许被修改的字段

    为什么 frozen：功能定义一旦写入就不该被 Agent 改写——
    只允许在 mark_passed() 里生成一个"仅 passes 变化"的新对象。
    """

    id: str
    description: str
    passes: bool = False

    def as_dict(self) -> dict[str, Any]:
        """序列化成 JSON 友好的字典。"""
        return {"id": self.id, "description": self.description, "passes": self.passes}


@dataclass
class FeatureList:
    """JSON 功能清单：对抗"过早宣布胜利"的结构化计划。

    字段：
        path:     磁盘文件路径（JSON）
        features: 功能项列表

    为什么 JSON 而非 Markdown（教案 10.2.3）：模型更不容易"顺手重写"整份 JSON，
    配合只暴露 mark_passed() 一个写接口，把修改范围锁死在 passes 字段上。
    Java 类比：不可变的 build plan + 仅开放 setPassed(id) 的受控 DAO。
    """

    path: Path
    features: list[Feature]

    @classmethod
    def load(cls, path: str | Path) -> FeatureList:
        """从 JSON 文件读回清单；文件不存在则返回一个空清单（不自动建文件）。"""
        target = Path(path)
        if not target.exists():
            return cls(path=target, features=[])
        data = json.loads(target.read_text(encoding="utf-8"))
        features = [
            Feature(id=item["id"], description=item["description"], passes=bool(item["passes"]))
            for item in data["features"]
        ]
        return cls(path=target, features=features)

    def save(self) -> Path:
        """写回 JSON；parents=True 保证 doc/ch10/ 这样的路径一次到位。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": FEATURE_LIST_VERSION,
            "features": [feature.as_dict() for feature in self.features],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.path

    def next_pending(self) -> Feature | None:
        """按清单顺序取第一个未完成功能——"每次只做一个功能"的落点。"""
        return next((feature for feature in self.features if not feature.passes), None)

    def all_done(self) -> bool:
        """是否全部完成；空清单不算完成（防止空计划被当成胜利）。"""
        return bool(self.features) and all(feature.passes for feature in self.features)

    def mark_passed(self, feature_id: str) -> bool:
        """只把指定功能的 passes 改成 True，其余字段一字不动。

        返回：
            True = 状态真的变化了；False = 本来就已完成（幂等）
        异常：
            KeyError —— feature_id 不存在。宁可报错也不静默造一个假功能，
            这样 Agent 无法靠"标记一个不存在的项"伪造进度。

        实现方式：用 dataclasses.replace 生成新对象（第 05 章裁剪视图的同一手法），
        原 Feature 是 frozen 的，改不了——这正好把"只允许改 passes"写进类型系统。
        """
        for index, feature in enumerate(self.features):
            if feature.id == feature_id:
                if feature.passes:
                    return False
                self.features[index] = replace(feature, passes=True)
                return True
        raise KeyError(feature_id)


@dataclass
class ProgressLog:
    """进度日志：跨窗口的"上一班交接记录"（教案 10.2.2）。

    字段：
        path: 日志文件路径（纯文本，追加写）
    设计：每行一段，用递增序号而非时间戳——演示可复现，也不依赖系统时钟。
    模型在新窗口开场时 tail() 几行，就能知道上次做到哪、环境是否干净。
    """

    path: Path

    def append(self, text: str) -> str:
        """追加一条进度；序号取当前行数+1。返回写入的那一行，便于打印。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        line = f"[{len(existing) + 1}] {text}"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return line

    def tail(self, n: int = 10) -> list[str]:
        """读最后 n 行；新会话上手只看最近进展，不把整本日志塞进窗口。"""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return lines[-n:]

    def clear(self) -> None:
        """重置日志（演示前用）；生产环境不该有这个方法。"""
        self.path.write_text("", encoding="utf-8")


@dataclass
class HarnessSession:
    """一个"班次"的固定上手流程与收尾动作（教案 10.2.4）。

    字段：
        features:  功能清单（唯一事实来源）
        progress:  进度日志
        workspace: 工作目录，用来确认 init.sh 是否存在

    两类失败的解法都落在这里：
        - 一次性做完 → 功能清单逼你"每次只选一个"
        - 过早宣布胜利 → finish() 在还有未完成时拒绝
    """

    features: FeatureList
    progress: ProgressLog
    workspace: Path

    @classmethod
    def open(cls, root: str | Path) -> HarnessSession:
        """打开一个工作区：定位 feature_list.json / progress.txt / init.sh。"""
        base = Path(root)
        return cls(
            features=FeatureList.load(base / "feature_list.json"),
            progress=ProgressLog(base / "progress.txt"),
            workspace=base,
        )

    def onboard(self) -> dict[str, Any]:
        """新会话的固定"上手流程"：确认目录 → 读进度 → 选下一个功能 → 看启动脚本。

        返回：
            结构化字典：cwd / 最近进度 / 下一个功能 / 剩余数量 / 启动脚本

        为什么返回字典而不是直接开工：这一步是**确定性的**，不花模型 token。
        把状态摆清楚再让模型决策，正是教案 10.2.4 "先确认应用没坏再选新功能"。
        """
        next_feature = self.features.next_pending()
        init_script = self.workspace / "init.sh"
        script_text = (
            init_script.read_text(encoding="utf-8") if init_script.exists() else None
        )
        return {
            "cwd": str(self.workspace.resolve()),
            "recent_progress": self.progress.tail(),
            "next_feature": next_feature.as_dict() if next_feature else None,
            "pending": sum(1 for feature in self.features.features if not feature.passes),
            "init_script": script_text,
        }

    def complete_feature(self, feature_id: str, note: str) -> dict[str, Any]:
        """完成一个功能：验证 → 标记 passes → 写进度 → 保存清单。

        参数：
            feature_id: 要标记的功能 id
            note:       本班做了什么、测试怎么验的（写进进度日志）
        返回：
            {"ok": True, "feature": id, "remaining": n} 或
            {"ok": False, "error": "unknown_feature" | "already_passed"}
        """
        if not any(feature.id == feature_id for feature in self.features.features):
            return {"ok": False, "error": "unknown_feature"}
        changed = self.features.mark_passed(feature_id)
        if not changed:
            return {"ok": False, "error": "already_passed"}
        remaining = sum(1 for feature in self.features.features if not feature.passes)
        self.progress.append(f"{feature_id} 完成：{note}；剩余 {remaining} 项")
        self.features.save()
        return {"ok": True, "feature": feature_id, "remaining": remaining}

    def finish(self) -> dict[str, Any]:
        """收尾检查：还有未完成功能就拒绝宣布胜利（对抗 premature victory）。

        返回：
            {"ok": True, "message": ...} 或 {"ok": False, "error": "premature_victory", ...}
        """
        pending = [feature.id for feature in self.features.features if not feature.passes]
        if pending:
            return {
                "ok": False,
                "error": "premature_victory",
                "pending": pending,
                "hint": "仍有未完成功能；每次只做一个，完成后再收尾",
            }
        return {"ok": True, "message": "全部功能已验证通过，可以收尾"}
