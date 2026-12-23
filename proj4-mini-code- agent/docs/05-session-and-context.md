# 第 05 课：JSONL 会话持久化与上下文观测

大模型本身不保存状态。多轮对话之所以能“记住”第 1 轮的要求，全靠我们把本次会话的历史按批次落盘，并在下一轮发给模型。同时，在学习上下文压缩之前，你必须先能**亲眼看到每次到底发了哪些消息给模型、大概占了多少 Token**。

**本课产出文件**：
- 新建 `mini_pi/session.py`（前半部分：会话落盘与上下文统计；第 06 课再往文件末尾追加压缩函数）
- 新建 `tests/test_session.py`（持久化与尾行容错测试）

---

## 1. 逐函数拆解 `mini_pi/session.py`（前半部分）

1. **`validate_session_id(session_id)`** `【直接复制 · 了解原理即可】`：用正则限制会话 ID 只能包含字母、数字、下划线和连字符，防止传入 `../../` 写到其他目录。
2. **`Session.open(sessions_dir, session_id)`** `【动手实现】`：
   - 不传 `session_id` 时创建新 `.jsonl` 文件；
   - 传入 `session_id` 时逐行解析已有记录。如果程序上次写到最后一行时意外中断留下半截残片，按字节找到最后一条完整记录，截掉尾部残片，再继续追加。如果完整记录只缺换行，补上换行。遇到中间行损坏则报错并保留文件原状。
3. **`Session._append_record` / `append_batch` / `append_compaction`** `【动手实现】`：以追加模式写入一行 JSON 并调用 `os.fsync()` 落盘。每个批次（`kind: "batch"`）把一次工具调用的 `assistant(tool_calls)` 和对应的全部 `tool` 结果打包在一起。
4. **`Session.get_all_batches` / `get_visible_batches` / `get_visible_messages`** `【动手实现】`：
   - `get_all_batches()` 始终返回完整原始历史，供回溯排查；
   - `get_visible_batches()` 计算实际发给模型的视图：若存在压缩检查点（`kind: "compaction"`），自动拼接为「最新摘要 + 保留的近期批次 + 压缩后新增批次」。
5. **`list_sessions(sessions_dir)`** `【直接复制 · 了解原理即可】`：扫描目录下全部 `.jsonl` 文件并按最近修改时间倒序返回。
6. **`estimate_tokens(value)` 与 `format_context_stats(messages, system, budget)`** `【动手实现】`：用 `UTF-8 字节数 / 3` 保守估算 Token 数，格式化输出系统提示词、对话消息占比以及每条消息的前 70 字摘要（供 CLI 的 `/context` 与 `--debug-messages` 使用）。

---

## 2. 编写会话与观测模块（新建 `mini_pi/session.py`）

在 `mini_pi/` 下新建 `mini_pi/session.py`，写入以下内容：

```python
"""会话持久化（JSONL）、上下文统计、旧工具输出微压缩与按批次摘要压缩。"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 【直接复制 · 了解原理即可】校验会话 ID，防止非法路径字符
SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_PATTERN.match(session_id):
        raise ValueError(f"不合法的会话 ID：{session_id}")
    return session_id


# 【动手实现】只追加 JSONL 会话管理器
class Session:
    """
    线性 JSONL 会话管理器（只追加，不覆写）：
    每次提交以一行 JSON 写入磁盘并刷盘；如果末尾因意外中断留下半行残片，重新打开时清理残片，再从最后一条完整记录后续写。
    """

    def __init__(self, sessions_dir: Path, session_id: str) -> None:
        self.id = validate_session_id(session_id)
        self.file_path = sessions_dir / f"{self.id}.jsonl"
        self.records: list[dict[str, Any]] = []

    @classmethod
    def open(cls, sessions_dir: Path, session_id: str | None = None) -> Session:
        sessions_dir.mkdir(parents=True, exist_ok=True)
        if session_id is None:
            session = cls(sessions_dir, uuid.uuid4().hex[:12])
            session.file_path.touch(exist_ok=False)
            return session

        session = cls(sessions_dir, session_id)
        with session.file_path.open("r+b") as log:
            while True:
                line_start = log.tell()
                line = log.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as err:
                    if any(rest.strip() for rest in log):
                        raise ValueError(f"会话日志在字节 {line_start} 处损坏，无法解析") from err
                    # 只移除最后的残片，下一批消息从完整记录的边界续写。
                    log.truncate(line_start)
                    break
                session.records.append(record)
                if not line.endswith(b"\n"):
                    log.write(b"\n")
                    break
        return session

    def _append_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.file_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self.records.append(record)

    def append_batch(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        record = {
            "kind": "batch",
            "id": uuid.uuid4().hex[:12],
            "time": datetime.now(timezone.utc).isoformat(),
            "messages": messages,
        }
        self._append_record(record)
        return record

    def append_compaction(self, summary: str, keep_ids: list[str]) -> dict[str, Any]:
        record = {
            "kind": "compaction",
            "id": uuid.uuid4().hex[:12],
            "time": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "keep_ids": keep_ids,
        }
        self._append_record(record)
        return record

    def get_all_batches(self) -> list[dict[str, Any]]:
        """返回完整原始批次（用于事后排查与审计）。"""
        return [r for r in self.records if r.get("kind") == "batch"]

    def get_visible_batches(self) -> list[dict[str, Any]]:
        """计算当前发给模型的可见批次：最新摘要 + 保留的近期批次 + 压缩后新增批次。"""
        last_compact = -1
        for idx, record in enumerate(self.records):
            if record.get("kind") == "compaction":
                last_compact = idx

        if last_compact < 0:
            return self.get_all_batches()

        checkpoint = self.records[last_compact]
        keep_set = set(checkpoint.get("keep_ids") or [])

        summary_batch = {
            "kind": "batch",
            "id": checkpoint["id"],
            "time": checkpoint["time"],
            "messages": [
                {"role": "user", "content": f"此前对话的历史摘要（供继续任务参考）：\n{checkpoint['summary']}"}
            ],
        }
        retained_before = [
            r for r in self.records[:last_compact] if r.get("kind") == "batch" and r.get("id") in keep_set
        ]
        added_after = [r for r in self.records[last_compact + 1 :] if r.get("kind") == "batch"]
        return [summary_batch, *retained_before, *added_after]

    def get_visible_messages(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for batch in self.get_visible_batches():
            result.extend(batch["messages"])
        return result


# 【直接复制 · 了解原理即可】列出目录下所有历史会话
def list_sessions(sessions_dir: Path) -> list[dict[str, Any]]:
    """列出目录下全部历史会话，按修改时间倒序排列。"""
    if not sessions_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sessions_dir.iterdir():
        if not path.is_file() or path.suffix != ".jsonl":
            continue
        session_id = path.stem
        if not SESSION_ID_PATTERN.match(session_id):
            continue
        items.append({"id": session_id, "updated_at": path.stat().st_mtime})
    items.sort(key=lambda item: item["updated_at"], reverse=True)
    return items


# 【动手实现】估算 Token 与格式化上下文清单
def estimate_tokens(value: Any) -> int:
    """粗略估算文本或消息数组的 Token 数（UTF-8 字节数除以 3）。"""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return math.ceil(len(text.encode("utf-8")) / 3)


def format_context_stats(messages: list[dict[str, Any]], system: str, budget: int) -> str:
    """格式化当前上下文的占用情况，便于在 CLI 中观测。"""
    sys_tokens = estimate_tokens(system)
    msg_tokens = estimate_tokens(messages)
    total = sys_tokens + msg_tokens

    counts = {"user": 0, "assistant": 0, "tool": 0}
    for m in messages:
        role = m.get("role", "")
        if role in counts:
            counts[role] += 1

    lines = [
        f"上下文统计：约 {total} / {budget} tokens（系统提示约 {sys_tokens}，对话消息约 {msg_tokens}）",
        f"消息条数：共 {len(messages)} 条（user={counts['user']}, assistant={counts['assistant']}, tool={counts['tool']}）",
    ]
    for idx, m in enumerate(messages, start=1):
        role = m.get("role", "unknown")
        if role == "tool":
            label = f"tool:{m.get('name', '')} id={m.get('tool_call_id', '')}"
        elif role == "assistant" and m.get("tool_calls"):
            names = ",".join(f"{c['function']['name']} id={c.get('id', '')}" for c in m["tool_calls"])
            label = f"assistant(calls:{names})"
        else:
            label = role
        preview = re.sub(r"\s+", " ", str(m.get("content", "")))[:70]
        lines.append(f"  [{idx}] {label} (~{estimate_tokens(m)} tok): {preview}")
    return "\n".join(lines)
```

---

## 3. 编写持久化测试（新建 `tests/test_session.py`）

在 `tests/` 下新建 `tests/test_session.py`：

```python
import tempfile
import unittest
from pathlib import Path

from mini_pi.session import Session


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

if __name__ == "__main__":
    unittest.main()
```

恢复后再追加一条消息，再次关闭、打开，检查三条历史都在。第二个测试覆盖完整 JSON 缺少行尾换行，以及日志中段损坏的情况。

在 PowerShell 中运行测试：

```powershell
python -m unittest tests/test_session.py -v
```

---

下一课：[第 06 课：两层上下文管理与安全压缩](./06-context-compaction.md)
