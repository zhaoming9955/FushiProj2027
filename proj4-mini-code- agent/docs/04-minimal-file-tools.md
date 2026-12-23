# 第 04 课：从纯 Shell 到极简 4 工具

第 02 课只用 `shell` 就能修掉简单的单行 Bug，但当你让纯 Shell Agent 去改一个包含多行、引号和中文的 Windows 文件时，很快会撞上三个问题：PowerShell 字符串转义出错、整文件覆写漏行、以及没有唯一匹配检查导致误改。

这一课我们新增 `read`、`write`、`edit` 三个结构化文件工具，把核心工具总数控制在 **4 个**（`shell` + `read` + `write` + `edit`），不再继续堆砌额外工具。

**本课产出文件**：
- 新建 `mini_pi/tools_files.py`
- 新建 `tests/test_tools.py`

---

## 1. 逐函数拆解 `mini_pi/tools_files.py`

这个文件分为上下两半：

### 上半部分：3 个底层防护函数 `【直接复制 · 了解原理即可】`
1. **`resolve_safe_path(root, input_path, allow_missing)`**：把相对路径解析到工作区目录内，拦住 `../` 越界访问、`.env` / `.git` / `__pycache__` 等敏感或巨大目录，并拒绝跟随符号链接。`write` 新建尚不存在的文件时传入 `allow_missing=True`。
2. **`read_text_file(file_path, max_bytes)`**：确认目标是普通文件，最多读取 512 KiB，并用 `b"\x00" in raw` 拦截图片、压缩包、可执行程序等二进制文件。
3. **`write_file_atomically(file_path, content, expected_old)`**：先写入带随机后缀的临时文件，再用 `os.replace` 一次性替换原文件（避免写到一半崩溃损坏原文件）；如果传了 `expected_old`，替换前再核对一次磁盘内容没有被外部改过。

### 下半部分：3 个核心工具执行函数 `【动手实现】`
4. **`run_read(args)`**：按 `offset`（起始行号，从 1 开始）和 `limit`（默认 120 行）返回带行号的文本视图；每页最多展示 16,000 字符。可读范围内有后续行时可以翻页；超过文件开头 512 KiB 时提示改用 `shell`。偏移量按行计数，无法靠增大偏移量越过字节上限。
5. **`run_write(args)`**：自动创建缺失的父目录（`mkdir(parents=True, exist_ok=True)`），然后调用 `write_file_atomically` 写入完整内容。
6. **`run_edit(args)`**：精确替换唯一匹配的 `oldText`，有两个 Windows 必备细节：
   - **CRLF 换行对齐**：`read` 返回的行号视图是 `\n`，如果原文件是 Windows 的 `\r\n`，首次 `text.find(old_text)` 找不到时，自动把 `oldText` 和 `newText` 的换行同步转为 `\r\n` 再查找替换；
   - **唯一性检查**：找不到或出现多处时明确抛错，原文件保持一字未动，让模型根据报错去 `read` 核对或补充更多上下文。

---

## 2. 编写文件工具模块（新建 `mini_pi/tools_files.py`）

在 `mini_pi/` 下新建 `mini_pi/tools_files.py`，写入以下完整代码：

```python
"""结构化文件工具：read / write / edit（与 shell 共同组成 4 工具极简模式）。"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any

from .tools_shell import Tool

# 【直接复制 · 了解原理即可】以下三个函数负责路径边界、二进制拦截与原子写入
BLOCKED_DIRS = {".git", ".mini-pi-py", "node_modules", "__pycache__", ".venv"}


def _is_hidden_name(name: str) -> bool:
    lower = name.lower()
    if lower == ".env" or lower.startswith(".env."):
        return True
    return lower in BLOCKED_DIRS


def resolve_safe_path(root: Path, input_path: str, allow_missing: bool = False) -> tuple[Path, str]:
    """
    将相对路径解析到工作区内部，拦截 ../ 越界、敏感目录与符号链接。
    返回 (绝对路径, 统一斜杠格式的相对路径)。
    """
    real_root = root.resolve()
    full_path = (real_root / input_path).resolve() if not Path(input_path).is_absolute() else Path(input_path).resolve()

    try:
        rel_path = full_path.relative_to(real_root)
    except ValueError as err:
        raise ValueError(f"路径不在允许访问的工作区范围内：{input_path}") from err

    if any(_is_hidden_name(part) for part in rel_path.parts):
        raise ValueError(f"路径不在允许访问的工作区范围内：{input_path}")

    current = real_root
    for part in rel_path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("文件工具不支持跟随符号链接")
        if not current.exists():
            if allow_missing:
                break
            raise FileNotFoundError(f"文件不存在：{input_path}")

    return full_path, rel_path.as_posix()


def read_text_file(file_path: Path, max_bytes: int = 512 * 1024) -> tuple[str, bool]:
    """读取纯文本文件：拒绝目录与二进制文件，超出 max_bytes 时返回截断标记。"""
    if not file_path.is_file():
        raise ValueError("目标不是普通文件")

    with file_path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)

    if b"\x00" in raw:
        raise ValueError("目标是二进制文件，无法作为文本读取")

    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    return text, truncated


def write_file_atomically(
    file_path: Path,
    content: str,
    expected_old: str | None = None,
) -> None:
    """先写入临时文件再原子替换目标文件，避免中途崩溃损坏原文件。"""
    temp_path = file_path.with_name(f"{file_path.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        with temp_path.open("wb") as fh:
            fh.write(content.encode("utf-8"))
        if expected_old is not None:
            current = file_path.read_bytes().decode("utf-8", errors="replace")
            if current != expected_old:
                raise RuntimeError("文件在编辑期间被外部修改，请重新读取后再试")
        os.replace(temp_path, file_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


# 【动手实现】核心文件工具：read / write / edit
def create_file_tools(root: Path) -> list[Tool]:
    """创建 read / write / edit 三个文件工具。"""

    def run_read(args: dict[str, Any]) -> str:
        path_str = str(args.get("path", "")).strip()
        if not path_str:
            raise ValueError("缺少必填参数：path")
        offset = max(1, int(args.get("offset", 1)))
        limit = min(300, max(1, int(args.get("limit", 120))))

        full_path, _ = resolve_safe_path(root, path_str)
        text, truncated = read_text_file(full_path)
        lines = re.split(r"\r?\n", text)
        if truncated and lines[-1] == "":
            lines.pop()
        start = offset - 1
        selected = lines[start : start + limit]
        numbered = "\n".join(f"{start + idx + 1}: {line}" for idx, line in enumerate(selected))

        notes = []
        if len(numbered) > 16000:
            notes.append("本页只显示前 16000 个字符。可减小 limit；单行超长时请用 shell 查看。")
        if start + len(selected) < len(lines):
            notes.append("可用 offset/limit 继续读取后续行。")
        if truncated:
            notes.append("read 最多读取文件开头 512 KiB，末行可能不完整。更后面的内容请用 shell 查看。")
        return "\n".join([numbered[:16000], *notes])

    def run_write(args: dict[str, Any]) -> str:
        path_str = str(args.get("path", "")).strip()
        if not path_str or "text" not in args:
            raise ValueError("缺少必填参数：path 或 text")
        full_path, rel_path = resolve_safe_path(root, path_str, allow_missing=True)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        write_file_atomically(full_path, str(args["text"]))
        return f"已写入 {rel_path}"

    def run_edit(args: dict[str, Any]) -> str:
        path_str = str(args.get("path", "")).strip()
        old_text = str(args.get("oldText", ""))
        new_text = str(args.get("newText", ""))
        if not path_str or not old_text:
            raise ValueError("path 与 oldText 不能为空")

        full_path, rel_path = resolve_safe_path(root, path_str)
        text, truncated = read_text_file(full_path)
        if truncated:
            raise ValueError("文件过大，超过精确编辑上限")

        match_index = text.find(old_text)
        # Windows 文件常为 CRLF(\r\n)，而 read 返回 LF(\n)，此处自动对齐换行符
        if match_index < 0 and "\r\n" in text:
            crlf_old = re.sub(r"\r?\n", "\r\n", old_text)
            crlf_index = text.find(crlf_old)
            if crlf_index >= 0:
                old_text = crlf_old
                new_text = re.sub(r"\r?\n", "\r\n", new_text)
                match_index = crlf_index

        if match_index < 0:
            raise ValueError("未在文件中找到完全匹配的 oldText，请先用 read 核对原文")
        if text.find(old_text, match_index + 1) >= 0:
            raise ValueError("oldText 在文件中出现多处，请补充更多上下文使其唯一")

        updated = text[:match_index] + new_text + text[match_index + len(old_text) :]
        write_file_atomically(full_path, updated, expected_old=text)
        return f"已更新 {rel_path}"

    path_field = {"type": "string", "description": "相对工作区根目录的文件路径"}

    return [
        Tool(
            name="read",
            description="读取工作区文本文件，返回带行号的内容。offset 从 1 开始，limit 为最多返回行数。",
            parameters={
                "type": "object",
                "properties": {
                    "path": path_field,
                    "offset": {"type": "integer", "description": "起始行号（默认 1）"},
                    "limit": {"type": "integer", "description": "最多返回行数（默认 120）"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            run=run_read,
        ),
        Tool(
            name="write",
            description="创建新文件，或用完整文本覆盖已有文件（自动创建缺失的父目录）。",
            parameters={
                "type": "object",
                "properties": {
                    "path": path_field,
                    "text": {"type": "string", "description": "要写入的完整文本内容"},
                },
                "required": ["path", "text"],
                "additionalProperties": False,
            },
            run=run_write,
        ),
        Tool(
            name="edit",
            description="精确替换文件中唯一匹配的 oldText（自动兼容 Windows CRLF 与 LF 换行符）。",
            parameters={
                "type": "object",
                "properties": {
                    "path": path_field,
                    "oldText": {"type": "string", "description": "原文件中需要替换的唯一文本片段"},
                    "newText": {"type": "string", "description": "替换后的新文本片段"},
                },
                "required": ["path", "oldText", "newText"],
                "additionalProperties": False,
            },
            run=run_edit,
        ),
    ]
```

---

## 3. 编写单元测试（新建 `tests/test_tools.py`）

在 `tests/` 下新建 `tests/test_tools.py`，写入以下完整代码：

```python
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
```

在 PowerShell 中运行测试：

```powershell
python -m unittest tests/test_tools.py -v
```

---

下一课：[第 05 课：JSONL 会话持久化与上下文观测](./05-session-and-context.md)
