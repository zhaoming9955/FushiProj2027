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

SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_PATTERN.match(session_id):
        raise ValueError(f"不合法的会话 ID：{session_id}")
    return session_id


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


def micro_compact(
    messages: list[dict[str, Any]],
    keep_recent_tools: int = 3,
    max_old_tool_chars: int = 600,
) -> list[dict[str, Any]]:
    """
    第一层上下文管理（微压缩）：
    不调模型、不改磁盘日志，仅把较早轮次中过长的 tool 输出折叠为简短占位符，
    完整保留最近 keep_recent_tools 条工具结果，且不破坏 tool_call_id 配对。
    """
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    protected = set(tool_indices[-keep_recent_tools:]) if keep_recent_tools > 0 else set()

    compacted: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        content = str(m.get("content", ""))
        if m.get("role") != "tool" or idx in protected or len(content) <= max_old_tool_chars:
            compacted.append(m)
            continue
        head = content[:240]
        name = m.get("name", "tool")
        folded = f"{head}\n...[较早的 {name} 输出共 {len(content)} 字符，已折叠；如需原文可重新查看]"
        compacted.append({**m, "content": folded})
    return compacted


def _format_messages_for_summary(messages: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for m in messages:
        role = m.get("role", "")
        if role == "tool":
            header = f"tool({m.get('name', '')})"
        elif role == "assistant" and m.get("tool_calls"):
            names = ", ".join(c["function"]["name"] for c in m["tool_calls"])
            header = f"assistant [调用工具: {names}]"
        else:
            header = role
        blocks.append(f"{header}:\n{str(m.get('content', ''))[:2200]}")
    return "\n\n".join(blocks)


def compact_session(
    session: Session,
    llm: Any,
    budget: int | None = None,
    system: str = "",
    keep_batches: int = 3,
) -> bool:
    """
    第二层上下文管理（按批次摘要压缩）：
    以“批次”为最小切割单位，保证助手 tool_calls 与对应 tool 结果成对留存或归档，绝不撕裂协议。
    """
    visible_batches = session.get_visible_batches()
    visible_messages = session.get_visible_messages()

    if budget is not None:
        total = estimate_tokens(visible_messages) + estimate_tokens(system)
        if total <= budget:
            return False

    keep_count = max(1, keep_batches)
    if len(visible_batches) <= keep_count:
        return False

    earlier_batches = visible_batches[:-keep_count]
    retained_batches = visible_batches[-keep_count:]
    earlier_messages: list[dict[str, Any]] = []
    for batch in earlier_batches:
        earlier_messages.extend(batch["messages"])

    summary_input = _format_messages_for_summary(earlier_messages)[:26000]
    reply = llm.complete(
        system="请用简洁中文总结以下对话历史。务必保留：用户的原始目标与约束条件、关键文件路径与规范依据、已完成的修改、测试结论以及尚未完成的事项。",
        messages=[{"role": "user", "content": summary_input}],
        tools=[],
    )
    summary_text = str(reply.get("content", "")).strip()[:6000]
    if not summary_text:
        raise RuntimeError("模型未能返回有效的会话摘要")

    if estimate_tokens(summary_text) >= estimate_tokens(earlier_messages):
        return False

    keep_ids = [batch["id"] for batch in retained_batches]
    session.append_compaction(summary_text, keep_ids)
    return True
