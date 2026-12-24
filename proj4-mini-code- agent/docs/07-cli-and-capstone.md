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
   - 定义 `prepare`：每轮调用模型前先检查预算执行 `compact_session`，再做 `micro_compact`；
   - 调用 `run_agent(...)` 完成本轮执行并落盘。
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

先在成品项目 `proj4-mini-code- agent/` 里运行下面两行。第一行跑旧测试，第二行让两个入口分别处理各自的例子。

```powershell
python -m unittest discover -s exercises/slugify -v
python -c "from exercises.slugify.slug import legacy_slug, slugify; print(legacy_slug('Hello World')); print(slugify('Hello   World'))"
```

旧测试通过，两个输出依次是 `hello_world` 和 `hello---world`。旧测试只管第一个函数。要让第二个函数的问题暴露出来，得为新版规则再写一条测试。

在看参考测试之前，先在 VS Code 中将课程仓库的 [slugify 起始文件夹](../exercises/slugify) **复制**到自己练习项目的 `playground/slugify`。保留原件，方便重做。起始目录里有旧代码、旧接口测试和新版规范，回归测试可以离线运行。

1. 切回自己的练习项目根目录，运行 `python -m unittest discover -s playground/slugify -v`，先确认旧接口测试通过。按 `docs_spec.md` 写一个新测试，覆盖连续空格与制表符，记下修改前的失败。
2. 配置真实模型后，用下面的命令打开一场新会话。先告诉 Agent “后续改造必须保留 `legacy_slug` 的下划线行为”，下一轮仅说“按工作区规范修复新版 URL，并运行测试”。把如何定位文件和修复实现留给 Agent。
3. 用 `/context` 查看消息，历史足够长时用 `/compact` 压缩，再用 `/context` 查看历史摘要。如果返回“当前历史较短”，继续让 Agent 核对规范和测试，积累更多批次后再试。最后自己再运行一次第 1 步的测试命令。

```powershell
python -m mini_pi.cli --model YOUR_MODEL --cwd ./playground/slugify --budget 1200 --debug-messages
```

交作业时附三份证据：新版测试在修改前的失败输出、新旧测试在修改后同时通过的输出，以及压缩后仍能看到旧入口约束的摘要片段。若模型漏掉约束，记录实际摘要并说明漏了什么。暂时没有模型服务时，可以独立完成代码和测试，用下一节的离线用例观察压缩；在作业中标明哪一步用的是脚本模型。

## 4. 用脚本模型做可重复的回归测试

只读成品时，在 `proj4-mini-code- agent/` 里运行 `python -m unittest discover -s tests -p "test_e2e.py" -v`。它会单独搭建临时目录，不会修改你刚才的练习。输出中的 `Ran 1 test` 指下面这一个完整场景。场景内先跑一项失败的新测试，修复后再跑新旧两项，子进程输出交给脚本检查。

下面的 `ScriptedCapstoneLLM` 预先给出工具调用顺序和摘要。读写文件、执行测试和保存会话都在临时目录中真实发生。这个用例用于检查组件接线；上一节的自由作答另外考察真实模型能否选对工具、学员能否判断任务是否完成。

毕业实战场景同时检验四件事：
1. **第 1 轮用户约束**：保留旧入口 `legacy_slug` 的下划线行为（后续不再重述）；
2. **工作区规范文档**：`docs_spec.md` 写明新版 `slugify` 将连续空白压缩为单个 `-`；
3. **读写改闭环**：`read` 看规范与代码 → `write` 新建 `test_slugify.py` → `shell` 跑失败 → `edit` 改 `slug.py` → `shell` 跑通过；
4. **低预算压缩**：中途触发上下文压缩，验证旧约束仍在摘要里、近期工具批次成对保留。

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

在 PowerShell 中运行全量测试：

```powershell
python -m unittest discover -s tests -v
```


---

拓展章节：
- [第 08 课（拓展 A）：Skills 按需加载](./08-extension-skills.md)
- [第 09 课（拓展 B）：MCP 最小客户端](./09-extension-mcp.md)
