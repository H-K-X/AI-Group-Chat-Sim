"""Async non-streaming Chat Completions adapter for the simulator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import unicodedata

import httpx

from .core import TurnError


@dataclass(frozen=True)
class GenerationRequest:
    system_prompt: str
    user_prompt: str


@dataclass(frozen=True)
class GenerationResult:
    text: str


def validate_reply(value: object, *, max_chars: int, max_lines: int) -> str:
    if not isinstance(value, str):
        raise TurnError("角色模型没有返回聊天正文。", code="LLM_REPLY_NOT_TEXT")
    if not value.strip():
        raise TurnError("角色模型返回的正文为空。", code="LLM_REPLY_EMPTY")
    value = value.replace("\r\n", "\n")
    if any(unicodedata.category(char) in {"Cc", "Cs"} and char != "\n" for char in value):
        raise TurnError("聊天正文包含不支持的字符。", code="LLM_REPLY_INVALID_CHARACTERS")
    if len(value) > max_chars:
        raise TurnError("聊天正文超出长度限制。", code="LLM_REPLY_TOO_LONG")
    if max(len(value.splitlines()), value.count("\n") + 1) > max_lines:
        raise TurnError("聊天正文超出行数限制。", code="LLM_REPLY_TOO_MANY_LINES")
    return value


def _parse_completion(payload: bytearray) -> GenerationResult:
    try:
        body = json.loads(payload)
        choices = body["choices"]
        if type(choices) is not list or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        message = choice["message"]
        if type(message) is not dict or message.get("role") != "assistant":
            raise ValueError
        if message.get("refusal") or choice.get("finish_reason") == "content_filter":
            raise TurnError("模型拒绝了这次生成。", code="LLM_RESPONSE_REFUSED")
        if choice.get("finish_reason") == "length":
            raise TurnError("模型回复因长度限制被截断。", code="LLM_RESPONSE_TRUNCATED")
        if message.get("tool_calls") or message.get("function_call") or choice.get("finish_reason") != "stop":
            raise TurnError("模型回复没有按单条文本完成。", code="LLM_RESPONSE_NOT_TEXT")
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError
    except (KeyError, TypeError, ValueError, RecursionError):
        raise TurnError("聊天接口返回了无法解析的响应。", code="LLM_RESPONSE_SCHEMA_INVALID") from None
    return GenerationResult(content)


class ChatCompletionGenerator:
    """Use a caller-owned HTTP client and a full Chat Completions endpoint."""

    def __init__(self, *, endpoint: str, model: str, api_key: str | None,
                 client: httpx.AsyncClient, timeout: float = 45.0, max_attempts: int = 2) -> None:
        if (type(timeout) not in {int, float} or not math.isfinite(timeout) or not 1 <= timeout <= 300
                or type(max_attempts) is not int or not 1 <= max_attempts <= 5):
            raise ValueError("模型超时须为 1–300 秒，尝试次数须为 1–5 次。")
        if api_key is not None and (not api_key or any(not 33 <= ord(char) <= 126 for char in api_key)):
            raise ValueError("API Key 必须为不含空格的可见 ASCII 字符。")
        self._endpoint = endpoint
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key is not None else {}
        self._client = client
        self._timeout = timeout
        self._max_attempts = max_attempts

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        body = {"model": self._model, "messages": [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ], "stream": False}
        for attempt in range(self._max_attempts):
            try:
                async with asyncio.timeout(self._timeout):
                    async with self._client.stream(
                        "POST", self._endpoint, json=body, headers=self._headers,
                        timeout=self._timeout, follow_redirects=False,
                    ) as response:
                        status = response.status_code
                        if 200 <= status < 300:
                            payload = bytearray()
                            async for chunk in response.aiter_bytes():
                                payload.extend(chunk)
                                if len(payload) > 1_048_576:
                                    raise TurnError("聊天接口响应过大。", code="LLM_RESPONSE_TOO_LARGE")
                            return _parse_completion(payload)
                        retry = status == 429 or 500 <= status < 600
                        error = TurnError(f"聊天接口返回 HTTP {status}。", code=f"LLM_HTTP_{status}")
            except (TimeoutError, httpx.TimeoutException):
                retry = True
                error = TurnError("聊天接口请求超时。", code="LLM_TIMEOUT")
            except (httpx.NetworkError, httpx.ProtocolError, httpx.ProxyError):
                retry = True
                error = TurnError("聊天接口连接失败。", code="LLM_NETWORK_ERROR")
            except (httpx.HTTPError, httpx.InvalidURL):
                retry = False
                error = TurnError("聊天接口请求无法完成。", code="LLM_REQUEST_FAILED")
            if not retry or attempt + 1 == self._max_attempts:
                raise error from None
            await asyncio.sleep(min(4, 0.25 * 2 ** attempt))
        raise AssertionError("a valid attempt limit always returns or raises")
