# Mini Pi Py

一个**零第三方依赖、纯 Python 标准库实现**的极简 Coding Agent 教学项目（支持 Python 3.10+）。

为了让初学者把注意力放在 Agent 的核心机制上，本项目直接沿用 OpenAI 兼容协议的消息字典格式，不需要安装任何外部库，也不需要配置虚拟环境。从第 01 课直接调用大模型 API 和第一次工具调用开始，逐步搭建出完整的 4 工具 Coding Agent（`shell`、`read`、`write`、`edit`），并实现会话持久化、上下文观测、两层压缩以及 Skills / MCP 拓展。

## 环境要求（以 Windows + PowerShell 为主）

- **Python**：`3.10` 及以上（零第三方依赖，无需 `pip install`）
- **编辑器**：推荐使用 VS Code（新建和编辑文件都在编辑器里完成，PowerShell 只用于运行程序与测试）
- **模型接口**：任意兼容 `/v1/chat/completions` 的模型服务（OpenAI、DeepSeek、通义千问、智谱或本地 Ollama）

## 快速运行

在仓库根目录 `mini-pi-py` 打开 PowerShell：

### 1. 离线演示（无需 API Key）

```powershell
python -m mini_pi.cli --demo --no-session --debug-messages "帮我看看 README.md"
```

在第二轮调试输出中，`assistant(calls:read id=…)` 和 `tool:read id=…` 应有相同的调用 ID。

### 2. 连接真实模型体验

```powershell
$env:OPENAI_API_KEY="你的密钥"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"   # 换其他服务商时修改此处
python -m mini_pi.cli --model YOUR_MODEL --shell-only --debug-messages "查看当前目录有哪些文件，并概括 README.md 的第一段"
```

### 3. 运行全部测试

```powershell
python -m unittest discover -s tests -v
```

## 项目文件结构（6 个核心模块 + 2 个拓展模块）

| 文件 | 职责 |
|---|---|
| `mini_pi/llm.py` | 大模型 HTTP 调用（非流式 JSON、SSE 流式解析、退避重试）与离线演示模型 |
| `mini_pi/tools_shell.py` | `Tool` 结构、`shell` 工具（Windows PowerShell / Unix Bash）与系统提示词拼装 |
| `mini_pi/agent.py` | Agent 核心循环（`execute_tool_call`、`run_agent`） |
| `mini_pi/tools_files.py` | `read`、`write`、`edit` 三个结构化文件工具（支持 CRLF 换行对齐与唯一匹配检查） |
| `mini_pi/session.py` | JSONL 会话持久化、上下文统计、旧工具输出微压缩与按批次摘要压缩 |
| `mini_pi/cli.py` | 终端交互入口（支持 `--shell-only`、`--debug-messages`、`/context`、`/compact`） |
| `mini_pi/extensions/skills.py` | 拓展 A：`SKILL.md` 元数据扫描与按需加载目录 |
| `mini_pi/extensions/mcp.py` | 拓展 B：零依赖 `stdio` JSON-RPC 2.0 MCP 客户端 |

## 开始学习

请前往 [`docs/README.md`](./docs/README.md) 查看完整课程路线；遇到不熟悉的 Python 语法时，可以随时查阅 [`docs/00-python-basics.md`](./docs/00-python-basics.md)。
