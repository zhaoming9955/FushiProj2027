import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from mini_pi.agent import run_agent
from mini_pi.session import Session, compact_session, micro_compact
from mini_pi.tools_files import create_file_tools
from mini_pi.tools_shell import build_system_prompt, create_shell_tool


class TestCapstoneE2E(unittest.TestCase):
    def test_same_session_constraint_spec_edit_and_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs_spec.md").write_text(
                "# URL 规范\n1. 新版 slugify 必须把连续空白压缩为单个连字符 -。\n2. 旧版 legacy_slug 保持下划线行为不变。\n",
                encoding="utf-8",
            )
            (root / "slug.py").write_text(
                "def legacy_slug(s: str) -> str:\n"
                "    return s.strip().lower().replace(' ', '_')\n\n"
                "def slugify(s: str) -> str:\n"
                "    return s.strip().lower().replace(' ', '-')\n",
                encoding="utf-8",
            )
            (root / "test_legacy.py").write_text(
                "import unittest\n"
                "from slug import legacy_slug\n"
                "class T(unittest.TestCase):\n"
                "    def test_legacy(self): self.assertEqual(legacy_slug('Hello World'), 'hello_world')\n"
                "if __name__ == '__main__': unittest.main()\n",
                encoding="utf-8",
            )

            session = Session.open(root / ".mini-pi-py" / "sessions")
            system = build_system_prompt(root)
            all_tools = [create_shell_tool(root), *create_file_tools(root)]
            tools = {t.name: t for t in all_tools}

            py = "python"
            script = [
                ("read", {"path": "docs_spec.md"}),
                ("read", {"path": "slug.py"}),
                (
                    "write",
                    {
                        "path": "test_slugify.py",
                        "text": (
                            "import unittest\n"
                            "from slug import slugify\n"
                            "class T(unittest.TestCase):\n"
                            "    def test_spaces(self): self.assertEqual(slugify('Hello   World'), 'hello-world')\n"
                            "if __name__ == '__main__': unittest.main()\n"
                        ),
                    },
                ),
                ("shell", {"command": f"{py} test_slugify.py"}),
                (
                    "edit",
                    {
                        "path": "slug.py",
                        "oldText": "def slugify(s: str) -> str:\n    return s.strip().lower().replace(' ', '-')",
                        "newText": "import re\n\ndef slugify(s: str) -> str:\n    return re.sub(r'\\s+', '-', s.strip().lower())",
                    },
                ),
                ("shell", {"command": f"{py} -m unittest test_legacy.py test_slugify.py"}),
            ]

            step = 0
            compacted_count = 0
            saw_summary = False

            class ScriptedCapstoneLLM:
                def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                    nonlocal step, saw_summary
                    if not tools:
                        assert "保留旧入口 legacy_slug" in messages[0]["content"]
                        return {
                            "role": "assistant",
                            "content": "关键约束：必须保留旧入口 legacy_slug 的原有行为；规范要求连续空白压缩为单个连字符。",
                        }

                    if messages and "此前对话的历史摘要" in messages[0].get("content", ""):
                        saw_summary = True
                        assert "保留旧入口 legacy_slug" in messages[0]["content"]

                    last = messages[-1]
                    if step == 4:
                        assert last["content"].startswith("退出码 1")
                    if step == 6:
                        assert last["content"].startswith("退出码 0")

                    if step >= len(script):
                        return {"role": "assistant", "content": "已按规范更新 slugify，新旧测试全部通过。"}

                    name, args = script[step]
                    step += 1
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": f"cap-{step}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                        ],
                    }

            llm = ScriptedCapstoneLLM()
            session.append_batch([{"role": "user", "content": "准备改造 slugify，务必保留旧入口 legacy_slug 的行为。" + ("项目背景说明。" * 120)}])
            session.append_batch([{"role": "assistant", "content": "明白，后续修改会保留 legacy_slug 行为。"}])

            def prepare(_msgs):
                nonlocal compacted_count
                if compact_session(session, llm, budget=450, system=system, keep_batches=2):
                    compacted_count += 1
                return micro_compact(session.get_visible_messages())

            result = run_agent(
                llm=llm,
                prompt="请按项目规范实现 slugify 的连续空白处理，补测试并验证。",
                tools=tools,
                history=session.get_visible_messages(),
                system=system,
                on_batch=session.append_batch,
                prepare_messages=prepare,
            )

            self.assertEqual(result["status"], "complete")
            self.assertGreaterEqual(compacted_count, 1)
            self.assertTrue(saw_summary)
            updated = (root / "slug.py").read_text(encoding="utf-8")
            self.assertIn("replace(' ', '_')", updated)
            self.assertIn("re.sub", updated)


if __name__ == "__main__":
    unittest.main()
