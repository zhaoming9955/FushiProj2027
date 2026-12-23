# Mini Pi Py 课程指南

这门课带你用**纯 Python 标准库**从零实现一个能在同一会话里持续工作的 Coding Agent。

为了让学习曲线尽可能平滑，课程遵循三条原则：
1. **先跑通，再加料**：第 01 课不写任何复杂数据结构和安全代码，直接用 50 行 Python 调大模型 API 并完成一次工具调用；第 02 课把它变成单工具（`shell`）的 Loop Agent；后面每一课只解决一个真实遇到的问题。
2. **逐函数拆解，明确教学分工**：每个函数都会在教程里单独讲清“做什么、为什么这么写、输入输出是什么”，并明确标出两类标签：
   - **`【动手实现】`**：Agent 核心机制，建议你亲手敲一遍；
   - **`【直接复制 · 了解原理即可】`**：系统兼容、安全防护、底层流读取等工程辅助代码，直接复制进对应文件即可，重点是看懂它解决了什么问题。
3. **面向 Windows + VS Code**：建文件夹和改代码都在 VS Code 里直接操作，PowerShell 只用于运行程序和跑测试。

---

从仓库根目录运行 `python -m mini_pi.cli --demo --no-session --debug-messages "帮我看看 README.md"`，先在两轮消息里找到同一个调用 ID。随后打开第 01 课，在单独的练习文件夹里写自己的版本。第 02 课的循环测试可以离线完成。

## 语法速查（按需查阅）

- **[第 00 课：本课程用到的 Python 语法与标准库速查](./00-python-basics.md)**

---

## 完整课程目录（7 课必修 + 2 课拓展）

| 阶段 | 课次 | 教程文档 | 本课核心与产出文件 |
|---|---|---|---|
| **起步** | 第 01 课 | [01-llm-and-tool-call.md](./01-llm-and-tool-call.md) | 调大模型 API + 第一次工具调用（单文件 `lesson1_tool_call.py`） |
| **核心循环** | 第 02 课 | [02-shell-loop-agent.md](./02-shell-loop-agent.md) | 单工具（`shell`）Loop Agent：`mini_pi/tools_shell.py`、`mini_pi/agent.py`、`mini_pi/llm.py`（基础版）、`tests/test_agent.py` |
| **流式与重试** | 第 03 课 | [03-streaming-and-retry.md](./03-streaming-and-retry.md) | 升级 `mini_pi/llm.py`（SSE 流式解析 + 退避重试）、`tests/test_llm.py` |
| **极简 4 工具** | 第 04 课 | [04-minimal-file-tools.md](./04-minimal-file-tools.md) | 从纯 Shell 痛点引出 `read`/`write`/`edit`：`mini_pi/tools_files.py`、`tests/test_tools.py` |
| **会话与观测** | 第 05 课 | [05-session-and-context.md](./05-session-and-context.md) | JSONL 会话持久化与上下文统计：`mini_pi/session.py`（前半部分）、`tests/test_session.py` |
| **上下文压缩** | 第 06 课 | [06-context-compaction.md](./06-context-compaction.md) | 两层上下文治理（微压缩 + 按批次摘要压缩）：补全 `mini_pi/session.py` 与 `tests/test_session.py` |
| **CLI 与毕业实战** | 第 07 课 | [07-cli-and-capstone.md](./07-cli-and-capstone.md) | 组装交互式终端与同会话兼容改造验收：`mini_pi/cli.py`、`tests/test_e2e.py` |
| **拓展 A** | 第 08 课 | [08-extension-skills.md](./08-extension-skills.md) | Skills 按需加载：`mini_pi/extensions/skills.py`、接入 `cli.py`、`tests/test_extensions.py` |
| **拓展 B** | 第 09 课 | [09-extension-mcp.md](./09-extension-mcp.md) | MCP 最小客户端：`mini_pi/extensions/mcp.py`、接入 `cli.py`、补全 `tests/test_extensions.py` |
