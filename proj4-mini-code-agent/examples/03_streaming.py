"""第 03 课 · 把离线构造的两段 SSE 数据拼成一条工具请求。"""

import json

import _project  # 将 Proj 4 加入本次运行的模块搜索路径
from mini_pi.llm import ApiError, parse_sse_stream


def frames():
    for part in ('{"path":', '"README.md"}'):
        print("收到参数片段", part)
        call = {"index": 0, "function": {"arguments": part}}
        if part == '{"path":':
            call["id"] = "read-1"
            call["function"]["name"] = "read"
        frame = {"choices": [{"delta": {"tool_calls": [call]}}]}
        yield f"data: {json.dumps(frame)}\n\n".encode()
    yield b"data: [DONE]\n\n"


if __name__ == "__main__":
    reply = parse_sse_stream(frames(), on_text=print)
    function = reply["tool_calls"][0]["function"]
    print("拼接完成", function["name"], json.loads(function["arguments"]))
    for status in (503, 400):
        error = ApiError("模拟 HTTP 错误", status)
        print(f"HTTP {status}", "允许重试" if error.retryable else "不重试")
