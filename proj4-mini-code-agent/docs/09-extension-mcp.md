# 第 09 课（拓展 B）：MCP 最小客户端

**离线演示**　打开 [09_mcp.py](../examples/09_mcp.py)，点击「运行 Python 文件」。本机启动一个教学用工具服务。观察客户端发现 `mcp_add_numbers`，再通过它算出 17 + 25 = 42。

MCP（Model Context Protocol）用于把“外部工具进程”与“Agent 主程序”解耦。最常见的本地传输方式是通过标准输入输出（`stdio`）收发每行一条 JSON-RPC 2.0 消息，整个流程只有 4 步：
1. `initialize`（握手）
2. `notifications/initialized`（确认就绪）
3. `tools/list`（获取外部工具列表与参数 Schema）
4. `tools/call`（执行外部工具并拿到返回文本）

**本课产出文件**：
- 新建 `mini_pi/extensions/mcp.py`
- 更新 `mini_pi/cli.py`（接入 `--mcp` 参数）
- 补全 `tests/test_extensions.py`

---

## 1. 逐函数拆解 `mini_pi/extensions/mcp.py`

1. **`McpStdioClient.connect` / `_notify` / `_request` / `close`** `【直接复制 · 了解原理即可】`
   - 用 `subprocess.Popen` 启动 MCP Server 子进程并接管 `stdin`/`stdout`；
   - `_request` 发送带自增 `id` 的 JSON-RPC 请求，并逐行读取 `stdout` 直到拿到匹配该 `id` 的响应；
   - `close` 在程序退出时关闭管道并结束子进程，避免僵尸进程和资源警告。
2. **`McpStdioClient.list_tools` / `call_tool`** `【动手实现】`
   - 分别调用 `tools/list` 和 `tools/call`，把返回的 `content` 文本块拼接成字符串；如果服务端返回 `isError: true`，抛出异常交给 `execute_tool_call` 转告模型。
3. **`load_mcp_tools(client, prefix)`** `【动手实现】`
   - 把远端工具逐个包装成我们第 02 课定义的 `Tool` 对象。接入后，`mini_pi/agent.py` 一行都不用改。

---

## 2. 编写零依赖 MCP 客户端（新建 `mini_pi/extensions/mcp.py`）

在 `mini_pi/extensions/` 下新建 `mini_pi/extensions/mcp.py`，写入以下完整代码：

```python
"""拓展 B：零第三方依赖的极简 stdio MCP（Model Context Protocol）客户端。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from ..tools_shell import Tool


class McpStdioClient:
    """
    通过标准输入输出（每行一条 JSON-RPC 2.0）与本地 MCP Server 通信：
    initialize -> notifications/initialized -> tools/list -> tools/call。
    """

    def __init__(self, command: list[str], cwd: Path | None = None) -> None:
        self.command = command
        self.cwd = cwd
        self.process: subprocess.Popen[str] | None = None
        self.next_id = 1

    # 【直接复制 · 了解原理即可】子进程启动、JSON-RPC 读写与关闭
    def connect(self) -> None:
        self.process = subprocess.Popen(
            self.command,
            cwd=str(self.cwd) if self.cwd else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mini-pi-py", "version": "1.0.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self.process or not self.process.stdin:
            raise RuntimeError("MCP 客户端尚未连接")
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self.process.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        if not self.process or not self.process.stdin or not self.process.stdout:
            raise RuntimeError("MCP 客户端尚未连接")

        req_id = self.next_id
        self.next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

        for raw_line in self.process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                err = msg["error"]
                raise RuntimeError(f"MCP 错误 ({err.get('code')})：{err.get('message')}")
            return msg.get("result")

        raise RuntimeError(f"MCP 进程在响应 {method} 前意外退出")

    # 【动手实现】列出外部工具与调用外部工具
    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else []
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        blocks = result.get("content") if isinstance(result, dict) else []
        parts = [
            str(block.get("text", "")) if block.get("type") == "text" else json.dumps(block, ensure_ascii=False)
            for block in (blocks or [])
        ]
        text = "\n".join(parts)
        if isinstance(result, dict) and result.get("isError"):
            raise RuntimeError(text or f"MCP 工具 {name} 执行失败")
        return text or json.dumps(result, ensure_ascii=False)

    def close(self) -> None:
        if self.process:
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream:
                    stream.close()
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None


# 【动手实现】把 MCP 工具包装成本项目统一的 Tool 对象
def load_mcp_tools(client: McpStdioClient, prefix: str = "mcp") -> list[Tool]:
    """将 MCP Server 暴露的工具列表包装为本项目统一的 Tool 对象。"""
    tools: list[Tool] = []
    for remote in client.list_tools():
        remote_name = str(remote.get("name", ""))
        local_name = f"{prefix}_{remote_name}" if prefix else remote_name
        schema = remote.get("inputSchema") or {"type": "object", "properties": {}, "required": []}

        def make_runner(tool_name: str):
            return lambda args: client.call_tool(tool_name, args)

        tools.append(
            Tool(
                name=local_name,
                description=str(remote.get("description") or f"MCP 工具：{remote_name}"),
                parameters=schema,
                run=make_runner(remote_name),
            )
        )
    return tools
```

---

## 3. 接入 `mini_pi/cli.py` 并运行全量测试

从已完成第 08 课的 CLI 开始。`--mcp` 启动本地服务，`tools/list` 的结果要一路传到 `ask_once`；程序退出时关闭子进程。

对照下面的差异逐处修改 `mini_pi/cli.py`。`+` 表示加入，`-` 表示移去，其余行用于定位。完成后运行本节末尾的测试。

```diff
--- a/mini_pi/cli.py
+++ b/mini_pi/cli.py
@@ -6,4 +6,5 @@
 import json
 import os
+import shlex
 import sys
 from pathlib import Path
@@ -11,4 +12,5 @@

 from .agent import run_agent
+from .extensions.mcp import McpStdioClient, load_mcp_tools
 from .extensions.skills import discover_skills, format_skill_catalog
 from .llm import DemoLLM, OpenAICompatibleLLM
@@ -41,8 +43,10 @@

 # 【动手实现】组装本轮工具字典
-def build_tool_map(root: Path, shell_only: bool) -> dict[str, Tool]:
+def build_tool_map(root: Path, shell_only: bool, extra_tools: list[Tool] | None = None) -> dict[str, Tool]:
     tools: list[Tool] = [create_shell_tool(root)]
     if not shell_only:
         tools.extend(create_file_tools(root))
+    if extra_tools:
+        tools.extend(extra_tools)
     return {tool.name: tool for tool in tools}

@@ -60,5 +64,5 @@

     system = resolve_system_prompt(state["root"], state["skills_dir"], state["shell_only"])
-    tools = build_tool_map(state["root"], state["shell_only"])
+    tools = build_tool_map(state["root"], state["shell_only"], state["extra_tools"])
     session: Session | None = state["session"]
     streamed = False
@@ -186,4 +190,5 @@
     parser.add_argument("--no-session", action="store_true", help="不落盘保存本次对话")
     parser.add_argument("--skills-dir", help="指定 Skills 目录（默认 <cwd>/skills）")
+    parser.add_argument("--mcp", help="挂载一个本地 stdio MCP Server 命令")
     args = parser.parse_args(argv)

@@ -195,4 +200,6 @@
     skills_dir = Path(args.skills_dir).resolve() if args.skills_dir else (root / "skills")
     llm = create_llm(args.demo, args.model)
+
+    mcp_client: McpStdioClient | None = None

     session: Session | None = None
@@ -215,20 +222,29 @@
         "budget": args.budget,
         "debug_messages": args.debug_messages,
+        "extra_tools": [],
     }

-    prompt_text = " ".join(args.prompt).strip()
-    if not prompt_text and sys.stdin.isatty():
-        start_interactive(state)
-        return 0
-    if not prompt_text:
-        prompt_text = sys.stdin.read().strip()
-    if not prompt_text:
-        parser.print_help()
-        return 0
-
-    result = ask_once(prompt_text, state)
-    if state["session"] is not None:
-        print(f"会话 ID：{state['session'].id}", file=sys.stderr)
-    return 0 if result["status"] == "complete" else 1
+    try:
+        if args.mcp:
+            mcp_client = McpStdioClient(shlex.split(args.mcp, posix=(os.name != "nt")), cwd=root)
+            mcp_client.connect()
+            state["extra_tools"] = load_mcp_tools(mcp_client, prefix="mcp")
+        prompt_text = " ".join(args.prompt).strip()
+        if not prompt_text and sys.stdin.isatty():
+            start_interactive(state)
+            return 0
+        if not prompt_text:
+            prompt_text = sys.stdin.read().strip()
+        if not prompt_text:
+            parser.print_help()
+            return 0
+
+        result = ask_once(prompt_text, state)
+        if state["session"] is not None:
+            print(f"会话 ID：{state['session'].id}", file=sys.stderr)
+        return 0 if result["status"] == "complete" else 1
+    finally:
+        if mcp_client is not None:
+            mcp_client.close()


```

打开 `tests/test_extensions.py`，替换为包含 Skills 与 MCP 模拟 Server 的完整测试：

```python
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
```

打开[测试视图](README.md#在编辑器里运行测试)，展开 `tests`，点击 `test_extensions.py` 旁的运行按钮。本课修改了命令行入口，也请点击顶部的“运行所有测试”检查其他功能。

在 `test_cli_mcp_stdio_tool_round_trip` 中，测试从 `main` 传入 `--mcp`，启动真实的本地测试进程。脚本模型确认工具列表含 `mcp_add_numbers`，调用后收到 `42`。可以临时断开 `extra_tools` 的传递，看到用例失败后再恢复。

---

返回课程目录：[docs/README.md](./README.md)
