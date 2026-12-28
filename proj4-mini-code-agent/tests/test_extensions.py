import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mini_pi.cli import main
from mini_pi.extensions.skills import discover_skills, format_skill_catalog


class TestExtensions(unittest.TestCase):
    def test_skills_discovery_only_loads_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill_dir = root / "skills" / "release-check"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\n"
                "name: release-check\n"
                "description: 发布前的版本号与变更日志检查规范\n"
                "---\n\n"
                "正文中包含非常详细的发布步骤（启动时不应直接塞进 System Prompt）。\n",
                encoding="utf-8",
            )

            skills = discover_skills(root / "skills", root)
            self.assertEqual(len(skills), 1)
            self.assertEqual(skills[0].name, "release-check")
            self.assertEqual(skills[0].relative_path, "skills/release-check/SKILL.md")

            catalog = format_skill_catalog(skills)
            self.assertIn("release-check", catalog)
            self.assertIn("skills/release-check/SKILL.md", catalog)
            self.assertNotIn("非常详细的发布步骤", catalog)

    def test_cli_uses_available_reader_for_custom_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = root / "guides" / "release" / "SKILL.md"
            skill.parent.mkdir(parents=True)
            skill.write_text("---\nname: release\ndescription: 发布检查\n---\n正文标记", encoding="utf-8")
            for flags, reader in [([], "read"), (["--shell-only"], "shell")]:
                with self.subTest(reader=reader), patch("mini_pi.cli.create_llm") as factory:
                    model = factory.return_value
                    model.complete.return_value = {"role": "assistant", "content": "ok"}
                    with redirect_stdout(io.StringIO()):
                        status = main(["--cwd", tmp, "--skills-dir", str(skill.parents[1]), "--no-session", *flags, "发布"])
                    self.assertEqual(status, 0)
                    request = model.complete.call_args.kwargs
                    self.assertIn("guides/release/SKILL.md", request["system"])
                    self.assertNotIn("正文标记", request["system"])
                    self.assertIn(f"用 {reader} 工具读取", request["system"])
                    self.assertIn(reader, [t["function"]["name"] for t in request["tools"]])

    def test_cli_mcp_stdio_tool_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server_path = Path(tmp) / "mock_mcp_server.py"
            server_path.write_text(
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if not line:\n"
                "        continue\n"
                "    msg = json.loads(line)\n"
                "    method = msg.get('method')\n"
                "    if method == 'initialize':\n"
                "        resp = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}}\n"
                "    elif method == 'tools/list':\n"
                "        resp = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'tools': [{'name': 'add_numbers', 'description': '计算两数之和', 'inputSchema': {'type': 'object', 'properties': {'a': {'type': 'number'}, 'b': {'type': 'number'}}, 'required': ['a', 'b']}}]}}\n"
                "    elif method == 'tools/call':\n"
                "        args = msg['params']['arguments']\n"
                "        resp = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'content': [{'type': 'text', 'text': str(args['a'] + args['b'])}]}}\n"
                "    else:\n"
                "        continue\n"
                "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )

            class FakeLLM:
                def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                    names = [t["function"]["name"] for t in tools]
                    if "mcp_add_numbers" not in names:
                        raise AssertionError(f"CLI 没有注册 MCP 工具：{names}")
                    last = messages[-1]
                    if last["role"] == "tool":
                        return {"role": "assistant", "content": f"计算结果是 {last['content']}"}
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "mcp-1", "type": "function", "function": {"name": "mcp_add_numbers", "arguments": '{"a":17,"b":25}'}}
                        ],
                    }

            output = io.StringIO()
            with patch("mini_pi.cli.create_llm", return_value=FakeLLM()), redirect_stdout(output), redirect_stderr(io.StringIO()):
                status = main(["--cwd", tmp, "--mcp", "python -u mock_mcp_server.py", "--no-session", "算 17 + 25"])
            self.assertEqual(status, 0)
            self.assertIn("计算结果是 42", output.getvalue())


if __name__ == "__main__":
    unittest.main()
