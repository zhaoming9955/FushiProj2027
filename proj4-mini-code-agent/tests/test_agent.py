import unittest
from typing import Any

from mini_pi.agent import run_agent
from mini_pi.tools_shell import Tool


class TestAgentLoop(unittest.TestCase):
    def test_two_turn_tool_loop(self) -> None:
        seen_roles: list[list[str]] = []

        echo_tool = Tool(
            name="echo",
            description="原样返回输入文本",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            run=lambda args: f"回声：{args['text']}",
        )

        class FakeLLM:
            def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                seen_roles.append([m["role"] for m in messages])
                last = messages[-1]
                if last["role"] == "tool":
                    self.assert_id = last["tool_call_id"]
                    return {"role": "assistant", "content": f"收到：{last['content']}"}
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "echo", "arguments": '{"text":"你好"}'}}
                    ],
                }

        llm = FakeLLM()
        result = run_agent(llm=llm, prompt="请测试 echo", tools={"echo": echo_tool})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["text"], "收到：回声：你好")
        self.assertEqual(llm.assert_id, "call-1")
        self.assertEqual(seen_roles, [["user"], ["user", "assistant", "tool"]])

    def test_max_turns_limit(self) -> None:
        noop = Tool(name="noop", description="返回 ok", parameters={"type": "object", "properties": {}}, run=lambda _: "ok")
        turns = 0

        class LoopLLM:
            def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                nonlocal turns
                turns += 1
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"c-{turns}", "type": "function", "function": {"name": "noop", "arguments": "{}"}}],
                }

        result = run_agent(llm=LoopLLM(), prompt="一直调用", tools={"noop": noop}, max_turns=3)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(turns, 3)


if __name__ == "__main__":
    unittest.main()
