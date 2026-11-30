"""第 01 章 · 模型层。

ChatModel 是抽象基类（对标 Java interface/abstract class），两个实现：

- MockChatModel：规则驱动，不联网、不花钱，用来看懂 Loop 的每一次转动。
- OpenAiChatModel：用 httpx 手写 OpenAI 兼容协议，看清"请求体/响应体"长什么样。

为什么先手写再上官方 SDK？因为 SDK 是壳，协议才是 Agent 的地基。
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from agentlab.kernel.protocol import ChatResponse, Message, ToolCall


class ChatModel(ABC):
    """模型抽象：所有实现只需要完成一次 chat 调用。"""

    @abstractmethod
    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        """给定完整历史和工具清单，返回模型这一轮的回答。"""


class MockChatModel(ChatModel):
    """教学假大脑：关键词触发工具调用，协议是真的，智能是演的。"""

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        last = messages[-1]

        # 上一轮发的工具结果回来了：模型据此给最终回答。
        if last.role == "tool":
            results = [m.content for m in messages if m.role == "tool"]
            return ChatResponse(Message("assistant", "执行结果：\n" + "\n".join(results)))

        user_text = next((m.content for m in reversed(messages) if m.role == "user"), "")
        calls: list[ToolCall] = []

        if "时间" in user_text or "几点" in user_text or "日期" in user_text:
            calls.append(ToolCall(id="call_time", name="get_time", arguments={}))

        if any(word in user_text for word in ("算", "计算", "乘以", "*", "+")):
            match = re.search(r"[\d(][\d\s.+\-*/()]*", user_text)
            if match:
                calls.append(
                    ToolCall(
                        id="call_calc",
                        name="calculator",
                        arguments={"expression": match.group().strip()},
                    )
                )

        if calls:
            return ChatResponse(
                Message("assistant", content="", tool_calls=calls),
                finish_reason="tool_calls",
            )

        return ChatResponse(Message("assistant", f"收到：{user_text}（Mock 模型回答）"))


class OpenAiChatModel(ChatModel):
    """手写 OpenAI 兼容 /chat/completions，不依赖厂商 SDK。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        endpoint: str = "chat/completions",
        timeout: float = 30.0,
    ) -> None:
        # httpx 的相对 URL 会替换 base_url 最后一段，所以这里强制以 / 结尾。
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.model_name = model_name
        self.endpoint = endpoint.lstrip("/")
        self.timeout = timeout

    @staticmethod
    def _to_dict(message: Message) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ]
        if message.tool_call_id:
            payload["tool_call_id"] = message.tool_call_id
        return payload

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [self._to_dict(m) for m in messages],
        }
        if tools:
            payload["tools"] = tools

        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            response = client.post(
                self.endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            data = response.json()

        choice = data["choices"][0]
        raw_message = choice["message"]
        tool_calls = [
            ToolCall(
                id=item["id"],
                name=item["function"]["name"],
                arguments=json.loads(item["function"]["arguments"] or "{}"),
            )
            for item in raw_message.get("tool_calls", [])
        ]
        return ChatResponse(
            message=Message(
                role=raw_message["role"],
                content=raw_message.get("content") or "",
                tool_calls=tool_calls,
            ),
            finish_reason=choice.get("finish_reason", "stop"),
            usage=data.get("usage", {}),
        )


def build_model(settings: Any) -> ChatModel:
    """工厂：没配 API Key 就自动降级到 Mock，保证开箱即跑。"""
    if settings.api_key:
        return OpenAiChatModel(
            base_url=settings.base_url,
            api_key=settings.api_key,
            model_name=settings.model_name,
        )
    return MockChatModel()


def model_from_env() -> ChatModel:
    """不加载 .env 的极简版本，供演示脚本使用。"""
    api_key = os.getenv("AGENT_API_KEY", "")
    if api_key:
        return OpenAiChatModel(
            base_url=os.getenv("AGENT_BASE_URL", "https://api.openai.com/v1"),
            api_key=api_key,
            model_name=os.getenv("AGENT_MODEL_NAME", "gpt-4o-mini"),
        )
    return MockChatModel()
