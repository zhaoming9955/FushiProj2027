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
