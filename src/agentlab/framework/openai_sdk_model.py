"""第 01 章 · 框架对照：官方 openai SDK。

和 kernel/model.py 的手写 httpx 版做同一件事。对比后你会发现：
SDK 省掉的是 URL 拼接、Header、JSON 解析这些样板，协议形状完全一样。

需要先安装：uv add openai
"""

from __future__ import annotations

import json
from typing import Any

from agentlab.framework.pydantic_model import from_kernel
from agentlab.kernel.model import ChatModel
from agentlab.kernel.protocol import ChatResponse, Message, ToolCall

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]


class SdkChatModel(ChatModel):
    """官方 SDK 版模型实现。"""

    def __init__(self, base_url: str, api_key: str, model_name: str) -> None:
        if OpenAI is None:
            raise RuntimeError("尚未安装 openai SDK，请执行：uv add openai")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        params: dict[str, Any] = {
            "model": self.model_name,
            "messages": [from_kernel(m).model_dump(exclude_none=True) for m in messages],
        }
        if tools:
            params["tools"] = tools

        response = self.client.chat.completions.create(**params)
        choice = response.choices[0]
        raw = choice.message

        tool_calls = [
            ToolCall(
                id=item.id,
                name=item.function.name,
                arguments=json.loads(item.function.arguments or "{}"),
            )
            for item in (raw.tool_calls or [])
        ]
        return ChatResponse(
            message=Message(
                role=raw.role,
                content=raw.content or "",
                tool_calls=tool_calls,
            ),
            finish_reason=choice.finish_reason,
            usage=response.usage.model_dump() if response.usage else {},
        )
