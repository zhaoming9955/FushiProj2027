# 第 07 课：组装交互式 CLI 与毕业实战

[课程目录](README.md) · [直接做毕业练习](#capstone) · [看离线结果](../README.md#复现六次工具调用)

把前六课写好的模块接到命令行入口 `mini_pi/cli.py`。这次练习里，用户第一轮要求保留旧网址的下划线，第二轮只交代新需求。修改完成后，要用测试证明这两条要求都满足了。

完成后，可以删掉第 01 课的 `lesson1_tool_call.py` 和第 02 课的 `demo_lesson2.py`，以后统一用 `python -m mini_pi.cli` 启动。

**本课产出文件**：
- 新建 `mini_pi/cli.py`（独立可运行版，暂不依赖第 08–09 课的拓展模块）
- 新建 `tests/test_e2e.py`

---

## 1. 逐函数拆解 `mini_pi/cli.py`

1. **`create_llm(demo, model_arg)`** `【动手实现】`：根据 `--demo` 或 `--model` / 环境变量创建模型客户端。
2. **`build_tool_map(root, shell_only)`** `【动手实现】`：按 `--shell-only` 决定只挂载 `shell`，还是挂载完整的 4 工具（`shell` + `read` + `write` + `edit`）。
3. **`ask_once(prompt, state)`** `【动手实现】`：
   - 定义 `on_event`：模型正文打印到 `stdout`，工具进度和 `--debug-messages` 上下文统计打印到 `stderr`；
   - 定义 `prepare`：保存会话时按预算尝试 `compact_session`，随后对可见消息执行 `micro_compact`。关闭会话保存时仅执行后者。
   - 调用 `run_agent(...)` 完成本轮执行，启用会话保存时按批次写入日志。
4. **`handle_slash_command(line, state)`** `【动手实现】`：处理交互模式下的 `/help`、`/context`、`/compact`、`/sessions`、`/resume`。
5. **`start_interactive(state)` 与 `main(argv)`** `【直接复制 · 了解原理即可】`：使用标准库 `argparse` 解析命令行参数，支持交互式多轮对话与单次命令执行，并捕获 `KeyboardInterrupt`（`Ctrl+C`）。

---

## 2. 编写终端入口（新建 `mini_pi/cli.py`）

在 `mini_pi/` 下新建 `mini_pi/cli.py`，写入以下完整代码：

```python
"""命令行入口：支持单次提问、交互式多轮对话与上下文观测。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .agent import run_agent
from .llm import DemoLLM, OpenAICompatibleLLM
from .session import Session, compact_session, format_context_stats, list_sessions, micro_compact
from .tools_files import create_file_tools
from .tools_shell import Tool, build_system_prompt, create_shell_tool

SLASH_HELP = """交互模式斜杠命令：
  /help              显示帮助
  /context           查看当前会话的上下文 Token 估算与消息清单
  /compact           手动触发会话摘要压缩
  /sessions          列出已保存的历史会话
  /resume [ID]       切换或恢复历史会话
  /exit              退出程序"""


# 【动手实现】按参数创建模型客户端
def create_llm(demo: bool, model_arg: str | None) -> Any:
    if demo:
        return DemoLLM()
    model_name = model_arg or os.environ.get("MINIPI_MODEL")
    if not model_name:
        raise ValueError("请通过 --model 或环境变量 MINIPI_MODEL 指定模型名，或传入 --demo 离线演示")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("请先设置环境变量 OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return OpenAICompatibleLLM(model=model_name, api_key=api_key, base_url=base_url)


# 【动手实现】组装本轮工具字典
def build_tool_map(root: Path, shell_only: bool) -> dict[str, Tool]:
    tools: list[Tool] = [create_shell_tool(root)]
    if not shell_only:
        tools.extend(create_file_tools(root))
    return {tool.name: tool for tool in tools}


# 【动手实现】执行单次提问，把会话落盘、自动压缩和流式打印接进 run_agent
def ask_once(prompt: str, state: dict[str, Any]) -> dict[str, Any]:
    if not state["no_session"] and state["session"] is None:
        state["session"] = Session.open(state["sessions_dir"])

    system = build_system_prompt(state["root"], shell_only=state["shell_only"])
    tools = build_tool_map(state["root"], state["shell_only"])
    session: Session | None = state["session"]
    streamed = False

    def on_event(event: dict[str, Any]) -> None:
        nonlocal streamed
        kind = event["kind"]
        if kind == "turn.start":
            streamed = False
            if state["debug_messages"]:
                print(f"\n--- [第 {event['turn']} 轮发送给模型的上下文] ---", file=sys.stderr)
                print(format_context_stats(event["messages"], system, state["budget"]), file=sys.stderr)
                print("----------------------------------------", file=sys.stderr)
        elif kind == "text.delta":
            streamed = True
            print(event["text"], end="", flush=True)
        elif kind == "tool.start":
            if streamed:
                print("", flush=True)
                streamed = False
            print(f"[工具开始] {event['name']}", file=sys.stderr)
        elif kind == "tool.end":
            status = "失败" if event["error"] else "成功"
            print(f"[工具结束] {event['name']} ({status}, {event['ms']}ms)", file=sys.stderr)

    def prepare(current_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if session is not None:
            try:
                compact_session(session, state["llm"], budget=state["budget"], system=system)
            except Exception as exc:  # noqa: BLE001
                print(f"[压缩提示] {exc}", file=sys.stderr)
            return micro_compact(session.get_visible_messages())
        return micro_compact(current_messages)

    result = run_agent(
        llm=state["llm"],
        prompt=prompt,
        tools=tools,
        history=session.get_visible_messages() if session else None,
        system=system,
        on_event=on_event,
        on_batch=session.append_batch if session else None,
        prepare_messages=prepare,
    )

    if streamed:
        print("", flush=True)
    elif result["status"] == "complete" and result["text"]:
        print(result["text"])

    if result["status"] != "complete":
        print(f"[运行结束: {result['status']}] {result['text']}", file=sys.stderr)
    return result


# 【动手实现】处理交互模式斜杠命令
def handle_slash_command(line: str, state: dict[str, Any]) -> str:
    parts = line[1:].split(" ", 1)
    cmd = parts[0].strip()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "help":
        return SLASH_HELP
    if cmd == "context":
        system = build_system_prompt(state["root"], shell_only=state["shell_only"])
        session: Session | None = state["session"]
        msgs = micro_compact(session.get_visible_messages()) if session else []
        return format_context_stats(msgs, system, state["budget"])
    if cmd == "sessions":
        return json.dumps(list_sessions(state["sessions_dir"]), ensure_ascii=False, indent=2)
    if cmd == "resume":
        if state["no_session"]:
            raise ValueError("当前处于 --no-session 模式，无法恢复会话")
        sessions = list_sessions(state["sessions_dir"])
        target_id = arg or (sessions[0]["id"] if sessions else "")
        if not target_id:
            raise ValueError("当前还没有已保存的历史会话")
        state["session"] = Session.open(state["sessions_dir"], target_id)
        return f"已切换到会话：{state['session'].id}"
    if cmd == "compact":
        if state["session"] is None:
            raise ValueError("压缩功能需要启用会话持久化（请勿使用 --no-session）")
        done = compact_session(state["session"], state["llm"])
        return "会话历史已完成摘要压缩" if done else "当前历史较短，无需压缩"
    raise ValueError(f"未知命令：/{cmd}（输入 /help 查看所有命令）")


# 【直接复制 · 了解原理即可】交互式循环与命令行参数入口
def start_interactive(state: dict[str, Any]) -> None:
    print("欢迎使用 Mini Pi Py。输入 /help 查看命令，输入 /exit 退出。")
    while True:
        try:
            line = input("mini-pi-py › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            break

        if not line:
            continue
        if line in ("/exit", "/quit"):
            break

        try:
            if line.startswith("/"):
                print(handle_slash_command(line, state))
            else:
                ask_once(line, state)
        except KeyboardInterrupt:
            print("\n已取消当前轮次。", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"错误：{exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mini Pi Py —— 极简 Coding Agent")
    parser.add_argument("prompt", nargs="*", help="单次执行的提示词；留空则进入交互模式")
    parser.add_argument("--cwd", default=".", help="指定工作区目录（默认当前目录）")
    parser.add_argument("--model", help="指定模型名（也可设环境变量 MINIPI_MODEL）")
    parser.add_argument("--demo", action="store_true", help="使用离线演示模型")
    parser.add_argument("--shell-only", action="store_true", help="只启用 shell 工具")
    parser.add_argument("--budget", type=int, default=24000, help="自动压缩的估算 Token 预算（默认 24000）")
    parser.add_argument("--debug-messages", action="store_true", help="每轮调用前打印上下文统计")
    parser.add_argument("--continue", dest="continue_last", action="store_true", help="恢复最近一次历史会话")
    parser.add_argument("--resume", help="恢复指定 ID 的历史会话")
    parser.add_argument("--no-session", action="store_true", help="不落盘保存本次对话")
    args = parser.parse_args(argv)

    if args.budget < 256:
        raise ValueError("--budget 必须是至少为 256 的整数")

    root = Path(args.cwd).resolve()
    sessions_dir = root / ".mini-pi-py" / "sessions"
    llm = create_llm(args.demo, args.model)

    session: Session | None = None
    if not args.no_session:
        resume_id = args.resume
        if not resume_id and args.continue_last:
            saved = list_sessions(sessions_dir)
            resume_id = saved[0]["id"] if saved else None
        if resume_id:
            session = Session.open(sessions_dir, resume_id)

    state: dict[str, Any] = {
        "root": root,
        "sessions_dir": sessions_dir,
        "llm": llm,
        "session": session,
        "no_session": args.no_session,
        "shell_only": args.shell_only,
        "budget": args.budget,
        "debug_messages": args.debug_messages,
    }

    prompt_text = " ".join(args.prompt).strip()
    if not prompt_text and sys.stdin.isatty():
        start_interactive(state)
        return 0
    if not prompt_text:
        prompt_text = sys.stdin.read().strip()
    if not prompt_text:
        parser.print_help()
        return 0

    result = ask_once(prompt_text, state)
    if state["session"] is not None:
        print(f"会话 ID：{state['session'].id}", file=sys.stderr)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"启动失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
```

---

<a id="capstone"></a>

## 3. 毕业题 · 给已有项目改 URL 规则

### 在成品里观察修复

在 VS Code 打开 `proj4-mini-code-agent`，从“运行和调试”中选择“修复练习”。按[项目首页的断点步骤](../README.md#复现六次工具调用)，在第 4 和第 6 次调用后查看 `last` 里的 `content`。一次返回退出码 1，另一次返回 0。打开[起始代码](../exercises/slugify/slug.py)会发现文件仍然保持原样，测试修改的是临时副本。

### 在自己的副本里练习

1. 在文件管理器里复制 [slugify 起始文件夹](../exercises/slugify)，粘贴到练习项目的 `playground` 下。展开 `playground/slugify`，应能看到 `slug.py`、`docs_spec.md` 和 `test_legacy.py`。
2. 点击“文件 → 新建窗口”，在新窗口里只打开刚复制的 `playground/slugify` 文件夹。在左侧烧杯图标“测试”中配置 `unittest`，测试目录选当前文件夹 `.`，文件模式选 `test_*.py`。点击 `test_legacy.py` 旁的运行按钮，确认旧测试通过。这个文件只定义了测试类，直接点击编辑器里的“运行 Python 文件”不会执行测试。
3. 在副本中新建 `test_slugify.py`，粘贴下方代码并保存。点击测试面板的刷新按钮，展开新文件，运行这两项测试。改动前，两项都应失败。点开失败项，比对实际值和期望值。

```python
import unittest

from slug import slugify


class TestSlugify(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(slugify("Hello   World"), "hello-world")

    def test_tab(self):
        self.assertEqual(slugify("Hello\tWorld"), "hello-world")
```

可以自己改 `slug.py`，也可以让接入模型服务的助手在练习副本里修改。完成后点击测试面板的“运行所有测试”。**这里应有三个绿色对勾**，包括原有的旧入口测试和刚增加的两项。成品的离线脚本只覆盖旧入口和连续空格，制表符是本节新增的练习。

<details>
<summary>选做 · 让模型在同一次会话中改代码并保留旧约束</summary>

按[模型服务说明](../README.md#接入模型服务)配置服务地址、模型名和密钥。回到包含 `mini_pi/` 和 `playground/` 的项目窗口，打开 PowerShell。命令会让模型使用本机工具，请使用不含私人文件的练习副本。

```powershell
python -m mini_pi.cli --cwd ./playground/slugify --budget 1200 --debug-messages
```

第一轮告诉助手“后续改造必须保留 legacy_slug 的下划线行为”。第二轮只说“按工作区规范修复新版 URL，并运行测试”。记录模型实际提出的调用和工具返回的结果。

在交互窗口输入 `/context` 查看各条消息的开头。用 `/compact` 手动请求摘要。如果历史太短或摘要没有缩短内容，程序不会新增压缩记录。可以继续核对文件和测试后再试。

每条消息的预览最多只有 70 个字符。要确认约束是否保留，请在 VS Code 展开 `playground/slugify/.mini-pi-py/sessions`，打开本次会话的 JSONL 文件，查找最后一条 `"kind": "compaction"` 记录，核对 `summary` 的完整内容。没有记录时，注明这次未产生摘要。

</details>

交作业时附上改动前的失败输出、改动后新旧测试的结果。做了摘要实验的同学也请附上保留或遗漏旧约束的证据，标明是脚本模型还是真实模型。

## 4. 用脚本模型做可重复的回归测试

`ScriptedCapstoneLLM` 按脚本提供调用顺序、修改内容和摘要。程序实际读写临时文件、执行测试并保存会话。外层只报告 `Ran 1 test`，因为两次子进程运行都由同一个测试方法检查。

毕业实战场景同时检验四件事：
1. **第 1 轮用户约束**：保留旧入口 `legacy_slug` 的下划线行为（后续不再重述）；
2. **工作区规范文档**：`docs_spec.md` 写明新版 `slugify` 将连续空白压缩为单个 `-`；
3. **读写改闭环**：`read` 看规范与代码 → `write` 新建 `test_slugify.py` → `shell` 跑失败 → `edit` 改 `slug.py` → `shell` 跑通过；
4. **低预算压缩**：中途触发上下文压缩，验证旧约束仍在摘要里。近期工具批次是否成对保留由[第 06 课](06-context-compaction.md)的会话测试另行核对。

在 `tests/` 下新建 `tests/test_e2e.py`，写入以下完整代码：

```python
import json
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
```

---

## 5. 运行回归测试

打开[测试视图](README.md#在编辑器里运行测试)，展开 `tests`，点击 `test_e2e.py` 旁的运行按钮。本课修改了命令行入口，也请点击顶部的“运行所有测试”检查其他功能。


---

拓展章节：
- [第 08 课（拓展 A）：Skills 按需加载](./08-extension-skills.md)
- [第 09 课（拓展 B）：MCP 最小客户端](./09-extension-mcp.md)
