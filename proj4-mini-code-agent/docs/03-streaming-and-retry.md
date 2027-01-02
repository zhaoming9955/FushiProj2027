# 第 03 课：SSE 流式输出与失败重试

**离线演示**　打开 [03_streaming.py](../examples/03_streaming.py)，点击「运行 Python 文件」。观察两段参数如何拼出 `README.md`，再比较 HTTP 503 和 400 的重试判断。数据来自本地构造的响应。

上一课的 `OpenAICompatibleLLM` 已经能跑通完整循环，但还有两个体验与稳定性短板：
1. 回复较长时会一直白等，直到服务端全部生成完才一次性打印；
2. 遇到 `429`（限流）或 `503`（临时繁忙）会直接抛错退出。

这一课我们升级 `mini_pi/llm.py`，给请求体按需加上 `stream: true`，实现 **SSE 逐帧解析** 与 **指数退避重试**，并补上单元测试 `tests/test_llm.py`。

**本课产出文件**：
- 更新 `mini_pi/llm.py`
- 新建 `tests/test_llm.py`

---

## 1. 一段回复怎样分批到达

请求体加上 `"stream": true` 后，服务端会陆续发来以 `data:` 开头的文本行。每段变化在 `choices[0].delta` 里。下面的例子把同一组参数拆成两段。解析器收到非空的 `finish_reason` 或 `[DONE]` 就能识别结束，遇到长度截断或提前断流则报错。

```text
data: {"choices":[{"delta":{"content":"我来查一下"}}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read","arguments":"{\"path\":"}}]}}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"README.md\"}"}}]}}]}
data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}
data: [DONE]
```

工具调用的参数会被切成多片到达，因此需要用 `call_buffers[index]` 把同一 `index` 的 `id`、`name`、`arguments` 逐片拼接完整。

---

收到 `finish_reason` 或 `[DONE]`，解析器才有依据结束本轮。若两者都没收到就读到 EOF，本轮报中断；已经打印的正文只显示一次。可以在本课测试里对比同一段文本后接结束帧和直接断流的两种结果。

## 2. 逐函数拆解升级后的 `mini_pi/llm.py`

1. **`ApiError`** `【动手实现】`：封装 HTTP 状态码，只把网络故障（0）、超时（408）、限流（429）与服务端错误（5xx）标为 `retryable = True`。
2. **`build_payload(model, system, messages, tools, stream)`** `【动手实现】`：新增 `stream` 开关；只在 `tools` 非空时写入 `tools` 字段（第 06 课做摘要压缩时会传 `tools=[]`）。
3. **`parse_json_response(data)`** `【动手实现】`：解析普通非流式响应；当 `finish_reason == "length"`（被长度截断）时明确抛错。
4. **`parse_sse_stream(response, on_text)`** `【动手实现】`：逐行遍历 `response`，收到 `delta.content` 立刻调用 `on_text` 实时打印，收到 `delta.tool_calls` 按 `index` 累加到 `call_buffers`，最后按 `index` 排序组装成标准 `assistant` 消息字典。
5. **`OpenAICompatibleLLM.complete(...)`** `【动手实现】`：如果调用方传了 `on_text` 就自动开流式，没传就走非流式；发生 `retryable` 错误且还没往屏幕上吐字时，按 `retry_delay * (2 ** attempt)` 退避重试。
6. **`DemoLLM`** `【直接复制 · 了解原理即可】`：不依赖 API Key 的离线演示模型，方便在没配密钥时验证 CLI 流程。

打开 `mini_pi/llm.py`，替换为以下完整代码：

```python
"""大模型接口调用模块：支持非流式 JSON、SSE 流式输出、指数退避重试与离线演示模型。"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable


# 【动手实现】封装 HTTP 错误与重试判断
class ApiError(Exception):
    """封装 HTTP 接口错误，标明状态码以及是否值得自动重试。"""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status
        # 网络异常(0)、超时(408)、限流(429)与服务端临时错误(5xx)允许重试
        self.retryable = status in (0, 408, 429) or status >= 500


# 【动手实现】构造请求体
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


# 【动手实现】解析非流式 JSON 响应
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


# 【动手实现】逐行解析 SSE 流式响应，拼接文本与分片工具调用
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


# 【动手实现】带流式与指数退避重试的完整客户端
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


# 【直接复制 · 了解原理即可】离线演示模型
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
```

---

## 3. 编写单元测试（新建 `tests/test_llm.py`）

在 `tests/` 下新建 `tests/test_llm.py`，写入以下完整代码：

```python
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from mini_pi.llm import ApiError, OpenAICompatibleLLM, parse_sse_stream


class _FakeHttpResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class TestLLM(unittest.TestCase):
    def test_non_streaming_json_response(self) -> None:
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "call_1", "type": "function", "function": {"name": "shell", "arguments": '{"command":"ls"}'}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ).encode("utf-8")

        with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(body)):
            llm = OpenAICompatibleLLM(model="gpt-demo", api_key="sk-test")
            reply = llm.complete(system="你是助手", messages=[{"role": "user", "content": "列目录"}], tools=[])

        self.assertEqual(len(reply["tool_calls"]), 1)
        self.assertEqual(reply["tool_calls"][0]["id"], "call_1")
        self.assertEqual(reply["tool_calls"][0]["function"]["name"], "shell")

    def test_sse_streaming_and_split_tool_calls(self) -> None:
        frames = [
            {"choices": [{"delta": {"content": "我来查一下"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read", "arguments": '{"path":'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"README.md"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        sse_text = "".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n"

        with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(sse_text.encode("utf-8"))):
            llm = OpenAICompatibleLLM(model="gpt-demo", api_key="sk-test")
            streamed: list[str] = []
            reply = llm.complete(
                system="你是助手",
                messages=[{"role": "user", "content": "读 README"}],
                tools=[],
                on_text=streamed.append,
            )

        self.assertEqual(reply["content"], "我来查一下")
        self.assertEqual(streamed, ["我来查一下"])
        self.assertEqual(reply["tool_calls"][0]["function"]["arguments"], '{"path":"README.md"}')

    def test_finish_reason_or_done_ends_stream(self) -> None:
        content = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
        endings = [b"data: [DONE]\n", b'data: {"choices":[{"finish_reason":"stop"}]}\n']
        for end in endings:
            with self.subTest(end=end):
                reply = parse_sse_stream(io.BytesIO(content + end), lambda _: None)
                self.assertEqual(reply["content"], "ok")

    def test_incomplete_stream_after_text_is_not_replayed(self) -> None:
        partial = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
        shown = []
        with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(partial)) as request:
            llm = OpenAICompatibleLLM(model="demo", api_key="test")
            with self.assertRaisesRegex(ApiError, "提前中断"):
                llm.complete("sys", [], [], on_text=shown.append)
        request.assert_called_once()
        self.assertEqual(shown, ["partial"])

    def test_retry_on_503(self) -> None:
        attempts = 0
        ok_body = json.dumps({"choices": [{"message": {"content": "重试成功"}, "finish_reason": "stop"}]}).encode("utf-8")

        def fake_open(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise urllib.error.HTTPError("http://test", 503, "busy", {}, io.BytesIO(b"server busy"))
            return _FakeHttpResponse(ok_body)

        with patch("urllib.request.urlopen", side_effect=fake_open):
            llm = OpenAICompatibleLLM(model="gpt-demo", api_key="sk-test", retry_delay=0.001)
            reply = llm.complete(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])

        self.assertEqual(attempts, 2)
        self.assertEqual(reply["content"], "重试成功")


if __name__ == "__main__":
    unittest.main()
```

打开[测试视图](README.md#在编辑器里运行测试)，展开 `tests`，点击 `test_llm.py` 旁的运行按钮。

---

下一课：[第 04 课：从纯 Shell 到极简 4 工具](./04-minimal-file-tools.md)
