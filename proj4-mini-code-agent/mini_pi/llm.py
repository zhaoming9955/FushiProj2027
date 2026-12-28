"""大模型接口调用模块：支持非流式 JSON、SSE 流式输出、指数退避重试与离线演示模型。"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable


class ApiError(Exception):
    """封装 HTTP 接口错误，标明状态码以及是否值得自动重试。"""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status
        # 网络异常(0)、超时(408)、限流(429)与服务端临时错误(5xx)允许重试
        self.retryable = status in (0, 408, 429) or status >= 500


def build_payload(
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    stream: bool = False,
) -> dict[str, Any]:
    """构造 /v1/chat/completions 请求体，只在有工具时附带 tools 字段。"""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
        "stream": stream,
    }
    if tools:
        payload["tools"] = tools
    return payload


def parse_json_response(data: dict[str, Any]) -> dict[str, Any]:
    """解析普通非流式 JSON 响应，返回标准 assistant 消息字典。"""
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    raw_calls = message.get("tool_calls") or []

    calls: list[dict[str, Any]] = []
    for item in raw_calls:
        fn = item.get("function") or {}
        calls.append(
            {
                "id": item.get("id", ""),
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", "{}"),
                },
            }
        )

    reply: dict[str, Any] = {
        "role": "assistant",
        "content": message.get("content") or "",
    }
    if calls:
        reply["tool_calls"] = calls
    if choice.get("finish_reason") == "length":
        raise ApiError("模型输出达到长度上限被截断", 0)
    return reply


def parse_sse_stream(
    response: Any,
    on_text: Callable[[str], None],
) -> dict[str, Any]:
    """逐行读取 SSE 响应流：实时推送文本增量，并按 index 拼接分片到达的工具调用。"""
    full_text = ""
    finish_reason = None
    saw_done = False
    call_buffers: dict[int, dict[str, str]] = {}

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            break
        if not payload:
            continue

        event = json.loads(payload)
        choice = (event.get("choices") or [{}])[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

        delta = choice.get("delta") or {}
        if delta.get("content"):
            chunk = delta["content"]
            full_text += chunk
            on_text(chunk)

        for piece in delta.get("tool_calls") or []:
            index = int(piece.get("index", 0))
            current = call_buffers.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if piece.get("id"):
                current["id"] += piece["id"]
            fn = piece.get("function") or {}
            if fn.get("name"):
                current["name"] += fn["name"]
            if fn.get("arguments"):
                current["arguments"] += fn["arguments"]

    if not saw_done and not finish_reason:
        raise ApiError("模型响应流提前中断，未收到结束信号", 0)
    if finish_reason == "length":
        raise ApiError("模型输出达到长度上限被截断", 0)

    reply: dict[str, Any] = {"role": "assistant", "content": full_text}
    if call_buffers:
        reply["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for _, call in sorted(call_buffers.items())
        ]
    return reply


class OpenAICompatibleLLM:
    """通用 OpenAI 兼容模型客户端（兼容 OpenAI / DeepSeek / 通义千问 / Ollama 等）。"""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        max_retries: int = 2,
        retry_delay: float = 0.5,
        timeout: int = 120,
    ) -> None:
        self.name = model
        self.api_key = api_key
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        use_stream = on_text is not None
        payload = build_payload(self.name, system, messages, tools, stream=use_stream)
        body_bytes = json.dumps(payload).encode("utf-8")

        attempt = 0
        while True:
            has_streamed = False

            def handle_delta(chunk: str) -> None:
                nonlocal has_streamed
                has_streamed = True
                if on_text:
                    on_text(chunk)

            try:
                req = urllib.request.Request(
                    self.url,
                    data=body_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if not use_stream:
                        data = json.loads(resp.read().decode("utf-8"))
                        return parse_json_response(data)
                    return parse_sse_stream(resp, handle_delta)
            except urllib.error.HTTPError as err:
                raw_err = err.read().decode("utf-8", errors="replace")[:200]
                api_err = ApiError(f"模型接口返回 {err.code}：{raw_err or err.reason}", err.code)
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                api_err = ApiError(f"网络请求失败：{err}", 0)
            except ApiError as err:
                api_err = err

            can_retry = (not has_streamed) and api_err.retryable and attempt < self.max_retries
            if not can_retry:
                raise api_err
            time.sleep(self.retry_delay * (2**attempt))
            attempt += 1


class DemoLLM:
    """离线演示模型（无需 API Key，可用于无网络时验证工具调用与 CLI 流程）。"""

    name = "demo-offline"

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        last = messages[-1] if messages else {}

        if not tools:
            summary = f"历史摘要：{str(last.get('content', ''))[:160]}"
            if on_text:
                on_text(summary)
            return {"role": "assistant", "content": summary}

        if last.get("role") == "tool":
            answer = f"已通过 {last.get('name', 'tool')} 获取结果：\n{str(last.get('content', ''))[:300]}"
            if on_text:
                on_text(answer)
            return {"role": "assistant", "content": answer}

        tool_names = [t["function"]["name"] for t in tools]
        if "read" in tool_names:
            chosen, args = "read", {"path": "README.md"}
        elif "shell" in tool_names:
            cmd = "Get-Content README.md -TotalCount 15" if os.name == "nt" else "head -n 15 README.md"
            chosen, args = "shell", {"command": cmd}
        else:
            chosen, args = tool_names[0], {}

        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"demo-{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": chosen, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        }
