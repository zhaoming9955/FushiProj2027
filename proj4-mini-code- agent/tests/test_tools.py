import sys
import tempfile
import unittest
from pathlib import Path

from mini_pi.tools_files import create_file_tools
from mini_pi.tools_shell import run_shell_command


class TestTools(unittest.TestCase):
    def test_shell_exit_code_and_truncation(self) -> None:
        cwd = Path.cwd()
        output = run_shell_command(cwd, "echo lite-ok; exit 3", timeout=10)
        self.assertIn("退出码 3", output)
        self.assertIn("lite-ok", output)

        cmd = 'python -c "print(\'A\' * 3000)"'
        truncated = run_shell_command(cwd, cmd, timeout=10, max_bytes=1024)
        self.assertIn("已截断", truncated)

    def test_read_reports_file_limit_at_end_of_readable_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "large.txt").write_bytes(b"1234567\n" * 65536 + b"END\n")
            reader = next(t for t in create_file_tools(root) if t.name == "read")
            first = reader.run({"path": "large.txt", "limit": 2})
            self.assertIn("offset/limit", first)
            beyond = reader.run({"path": "large.txt", "offset": 65537})
            self.assertIn("512 KiB", beyond)
            self.assertNotIn("offset/limit", beyond)
            self.assertNotIn("65537:", beyond)

    def test_file_tools_read_write_edit_crlf_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = {t.name: t for t in create_file_tools(root)}
            self.assertEqual(list(tools.keys()), ["read", "write", "edit"])

            tools["write"].run({"path": "hello.txt", "text": "第一行\r\n第二行\r\n第三行\r\n"})
            tools["edit"].run({"path": "hello.txt", "oldText": "第一行\n第二行", "newText": "改一\n改二"})
            raw = (root / "hello.txt").read_bytes().decode("utf-8")
            self.assertEqual(raw, "改一\r\n改二\r\n第三行\r\n")

            read_out = tools["read"].run({"path": "hello.txt", "offset": 1, "limit": 2})
            self.assertTrue(read_out.startswith("1: 改一\n2: 改二"))

            (root / "dup.txt").write_text("foo\nbar\nfoo\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "多处"):
                tools["edit"].run({"path": "dup.txt", "oldText": "foo", "newText": "baz"})
            with self.assertRaisesRegex(ValueError, "未在文件中找到"):
                tools["edit"].run({"path": "dup.txt", "oldText": "missing", "newText": "baz"})
            self.assertEqual((root / "dup.txt").read_text(encoding="utf-8"), "foo\nbar\nfoo\n")

            with self.assertRaisesRegex(ValueError, "范围内"):
                tools["write"].run({"path": "../escape.txt", "text": "bad"})
            (root / "bin.dat").write_bytes(b"\x01\x02\x00\x03")
            with self.assertRaisesRegex(ValueError, "二进制"):
                tools["read"].run({"path": "bin.dat"})


if __name__ == "__main__":
    unittest.main()
