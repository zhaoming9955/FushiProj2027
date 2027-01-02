# 第 06 课：两层上下文管理与安全压缩

**离线演示**　打开 [06_context.py](../examples/06_context.py)，点击「运行 Python 文件」。用固定摘要复现动图里的 1306 → 132 个估算词元。压缩后，请求和回执仍共用编号 `c1`。

每次读取文件都会给会话增加一段内容。直接截取最后十条消息，可能只留下工具结果，却丢掉对应的请求。我们把请求和结果放在同一个批次，压缩时一起保留或一起归档。

第 07 课接入命令行后，每轮对话按这个顺序准备上下文。

1. **有保存会话时，`compact_session` 检查预算。** 估算长度超过预算、可见批次多于要保留的批次时，程序尝试给较早的批次生成摘要。默认保留最近 3 个完整批次。摘要为空会报错，估算长度没有缩短则放弃本次压缩。
2. **`micro_compact` 整理本轮消息。** 在当前可见的消息里，最近 3 条工具结果保持原文。较早且过长的结果换成短提示。这个步骤只改本次发送的副本，不改磁盘日志。关闭会话保存时，仍会做这一步。

这里的“3 个批次”和“3 条工具结果”是两种单位。一条助手回复可以请求多次工具调用。预算只决定何时尝试压缩，压缩后仍可能超过预算。

Proj 3 用一次执行结果判分，Proj 4 要把执行结果带到下一轮。图中复现[会话测试](../tests/test_session.py)里保留最近一个批次的例子。旧消息变成摘要，编号 `c1` 的读取请求和结果一起保留。上下两行是压缩前后的可见消息，磁盘上的原始记录仍在。 本例设置 `keep_batches=1`。`estimate_tokens` 对两份可见消息算得 1,306 和 132。这两个数不含系统提示，压缩时判断摘要是否更短，则只比较摘要正文和被替换的旧消息。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/18-context.svg#still">
  <img width="100%" src="../../assets/progression/18-context.svg" alt="旧历史缩成摘要，调用和结果的 ID 都是 c1，两条消息一起保留。可见消息的估算词元数由 1306 降至 132。">
</picture>

**本课修改文件**：
- 在 `mini_pi/session.py` 末尾追加压缩函数
- 补全 `tests/test_session.py`

---

## 1. 逐函数拆解新增的 3 个函数

1. **`micro_compact(messages, keep_recent_tools, max_old_tool_chars)`** `【动手实现】`
   - 找出所有 `role == "tool"` 的索引，保护最后 `keep_recent_tools`（默认 3）条；
   - 对更早且正文超过 `max_old_tool_chars`（默认 600 字）的工具输出，用 `{**m, "content": folded}` 生成新字典，保留原来的 `tool_call_id` 和 `name`，绝不破坏调用配对。
2. **`_format_messages_for_summary(messages)`** `【直接复制 · 了解原理即可】`
   - 把要被压缩的旧消息整理成纯文本（截断单条超长内容），方便交给模型做总结。
3. **`compact_session(session, llm, budget, system, keep_batches)`** `【动手实现】`
   - 超过预算且批次数大于 `keep_batches` 时，按批次切成 `earlier_batches` 和 `retained_batches`；
   - 调用 `llm.complete(..., tools=[])` 生成摘要（传入空工具列表，防止模型在摘要时误调工具）；
   - 做防膨胀校验：如果摘要估算长度大于或等于原文，放弃本次压缩；否则调用 `session.append_compaction(summary_text, keep_ids)` 写入检查点，**原始日志一条不删**。

---

## 2. 追加压缩代码（编辑 `mini_pi/session.py`）

打开 `mini_pi/session.py`，在文件末尾追加以下完整代码：

```python
# 【动手实现】第一层上下文管理：折叠较早轮次的大段工具输出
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


# 【直接复制 · 了解原理即可】将旧消息格式化为纯文本交给模型做摘要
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


# 【动手实现】第二层上下文管理：按批次原子摘要压缩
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
```

---

## 3. 补全压缩测试（更新 `tests/test_session.py`）

打开 `tests/test_session.py`，替换为以下完整代码：

```python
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
```

打开[测试视图](README.md#在编辑器里运行测试)，展开 `tests`，点击 `test_session.py` 旁的运行按钮。

---

下一课：[第 07 课：组装交互式 CLI 与毕业实战](./07-cli-and-capstone.md)
