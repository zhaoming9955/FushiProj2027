import tempfile
import unittest
from pathlib import Path
from typing import Any

from mini_pi.session import Session, compact_session, micro_compact


class TestSessionAndCompaction(unittest.TestCase):
    def test_persistence_and_truncated_tail_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sessions_dir = Path(tmp)
            session = Session.open(sessions_dir)
            session.append_batch([{"role": "user", "content": "第一轮：保留旧接口"}])
            session.append_batch([{"role": "assistant", "content": "收到"}])

            with session.file_path.open("a", encoding="utf-8") as fh:
                fh.write('{"kind":"batch","broken":')

            reopened = Session.open(sessions_dir, session.id)
            self.assertEqual([m["content"] for m in reopened.get_visible_messages()], ["第一轮：保留旧接口", "收到"])
            reopened.append_batch([{"role": "user", "content": "继续修改"}])
            resumed = Session.open(sessions_dir, session.id)
            self.assertEqual([m["content"] for m in resumed.get_visible_messages()], ["第一轮：保留旧接口", "收到", "继续修改"])

    def test_missing_final_newline_and_mid_log_damage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Session.open(Path(tmp))
            session.append_batch([{"role": "user", "content": "第一条"}])
            original = session.file_path.read_bytes().rstrip(b"\r\n")
            session.file_path.write_bytes(original)
            reopened = Session.open(Path(tmp), session.id)
            reopened.append_batch([{"role": "user", "content": "第二条"}])
            self.assertEqual(len(Session.open(Path(tmp), session.id).get_visible_messages()), 2)

            damaged = b"{broken\n" + original
            session.file_path.write_bytes(damaged)
            with self.assertRaisesRegex(ValueError, "损坏"):
                Session.open(Path(tmp), session.id)
            self.assertEqual(session.file_path.read_bytes(), damaged)

    def test_micro_compact_folds_old_tool_outputs(self) -> None:
        long_text = "LOG_LINE\n" * 200
        messages = [
            {"role": "user", "content": "开始检查"},
            {"role": "tool", "tool_call_id": "t1", "name": "shell", "content": long_text},
            {"role": "tool", "tool_call_id": "t2", "name": "shell", "content": long_text},
            {"role": "tool", "tool_call_id": "t3", "name": "read", "content": "最近一次读取结果"},
        ]
        compacted = micro_compact(messages, keep_recent_tools=1, max_old_tool_chars=300)
        self.assertIn("已折叠", compacted[1]["content"])
        self.assertIn("已折叠", compacted[2]["content"])
        self.assertEqual(compacted[3]["content"], "最近一次读取结果")

    def test_batch_atomic_compaction_keeps_constraints_and_recent_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Session.open(Path(tmp))
            session.append_batch([{"role": "user", "content": "请保留 add 函数接口。" + ("历史背景" * 300)}])
            session.append_batch(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}],
                    },
                    {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "1: def add(a, b): return a + b"},
                ]
            )

            class SummaryLLM:
                def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                    assert "保留 add 函数接口" in messages[0]["content"]
                    return {"role": "assistant", "content": "关键约束：必须保留 add 函数接口。"}

            done = compact_session(session, SummaryLLM(), keep_batches=1)
            self.assertTrue(done)
            visible = session.get_visible_messages()
            self.assertEqual([m["role"] for m in visible], ["user", "assistant", "tool"])
            self.assertIn("保留 add 函数接口", visible[0]["content"])
            self.assertEqual(len(session.get_all_batches()), 2)


if __name__ == "__main__":
    unittest.main()
