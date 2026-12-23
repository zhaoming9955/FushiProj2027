# 第 01 课：调用大模型 API 与第一次工具调用

这一课我们**不建任何复杂目录，不写数据结构定义，也不写安全防护代码**。

只建一个 60 行的独立文件 `lesson1_tool_call.py`，用 Python 标准库直接给大模型发一次 HTTP 请求，再让它完成一次真实的工具调用。跑通这一课，你就看懂了所有 Coding Agent 最底层的通信原理。

**本课产出文件**：
- 新建 `lesson1_tool_call.py`（放在你的练习文件夹根目录即可，例如 `D:\my-agent-py\lesson1_tool_call.py`）

---

## 先观察一次离线调用

在下载的课程仓库根目录运行下面的命令。它使用成品 CLI 的演示模型，无需密钥；`read` 读取的是本机上的 README。后面动手写程序时，再切到自己的练习文件夹。

```powershell
python -m mini_pi.cli --demo --no-session --debug-messages "帮我看看 README.md"
```

在“第 2 轮发送给模型的上下文”里找到 `assistant(calls:read id=…)` 和 `tool:read id=…`。两处 ID 应相同。记下文件的第一行，再检查最终回答有没有用到它。这样即使模型服务尚未配好，也可以先学会核对一次调用。

## 1. 先看清一次工具调用到底发生了什么

大模型本身只是个“输入文字、输出文字”的远程接口，它既看不到你电脑上的文件，也查不到你本机的时间。所谓“工具调用（Tool Calling）”，本质上是你和模型之间的一次**两轮对话**：

```text
第 1 轮：
  你 -> 模型：附上工具说明书（tools），问“现在几点？顺便查一下当前目录有哪些文件”
  模型 -> 你：不直接回答，而是返回 tool_calls = [{ id: "call_1", name: "get_local_info", arguments: "{}" }]

你的 Python 代码：
  看到回复里有 tool_calls -> 在本地真正执行 get_local_info() -> 拿到真实结果

第 2 轮：
  你 -> 模型：把“原问题 + 模型刚才的回复 + 工具结果（带回同一个 tool_call_id）”一起再发一次
  模型 -> 你：不再调工具，根据你给的真实结果组织出最终回答
```

注意本课请求体只用到 3 个字段：`model`、`messages`、`tools`（流式 `stream` 留到第 03 课用到时再讲）。

---

## 2. 逐函数编写 `lesson1_tool_call.py`

在 VS Code 中新建 `lesson1_tool_call.py`，我们只写两个函数和一段 20 行的主流程。

### 函数 1：`call_llm(messages, tools)` `【动手实现】`
- **做什么**：把 `messages` 和 `tools` 打包成 JSON，用标准库 `urllib.request` 发送 POST 请求到 `/v1/chat/completions`，取出并返回 `choices[0]["message"]`。
- **为什么这么写**：直接返回服务端原始的 `message` 字典，这样下一轮可以直接把它原封不动塞回 `messages` 列表里，不需要做任何格式转换。

### 函数 2：`get_local_info()` `【动手实现】`
- **做什么**：读取本机当前时间和当前文件夹下的文件列表，拼成一段文本返回。这是模型自己绝对不可能知道的本地信息——如果模型最后准确说出了你电脑上的文件名，就证明工具调用真的生效了。

把下面完整代码写入 `lesson1_tool_call.py`：

```python
"""第 01 课：最小示例 —— 调用大模型 API 并完成一次两轮工具调用。"""

import json
import os
import urllib.request
from datetime import datetime
from pathlib import Path

API_KEY = os.environ["OPENAI_API_KEY"]
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
MODEL = os.environ.get("MINIPI_MODEL", "gpt-4o-mini")


# 【动手实现】函数 1：向大模型发送一次非流式请求，返回 assistant 消息字典
def call_llm(messages: list[dict], tools: list[dict]) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]


# 【动手实现】函数 2：一个极简本地工具，返回本机时间与当前目录的文件名
def get_local_info() -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    files = [p.name for p in sorted(Path(".").iterdir())]
    return f"当前时间：{now}\n当前目录文件：{', '.join(files)}"


# 给模型看的工具说明书（JSON Schema 格式）
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_local_info",
            "description": "获取用户电脑的当前本地时间以及当前工作目录的文件列表",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]


# 【动手实现】主流程：走完“第 1 轮提问 -> 本地执行工具 -> 第 2 轮拿最终答案”
def main() -> None:
    messages: list[dict] = [
        {"role": "system", "content": "你是一个务实的助手，需要本地信息时请调用工具。"},
        {"role": "user", "content": "现在几点了？我当前文件夹里有哪些文件？"},
    ]

    print("=== 第 1 轮：发给模型 ===")
    first_reply = call_llm(messages, TOOLS)
    print("模型返回：", json.dumps(first_reply, ensure_ascii=False, indent=2))

    tool_calls = first_reply.get("tool_calls") or []
    if not tool_calls:
        print("模型没有调用工具，直接回答：", first_reply.get("content"))
        return

    # 必须先把模型发起调用的 assistant 消息放进历史
    messages.append(first_reply)

    # 执行本地工具，并带着同一个 tool_call_id 把结果放进历史
    call = tool_calls[0]
    tool_output = get_local_info()
    print("\n=== 本地工具执行结果 ===\n" + tool_output)

    messages.append(
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": tool_output,
        }
    )

    print("\n=== 第 2 轮：带工具结果再发给模型 ===")
    print("回传给模型的工具结果：", json.dumps(messages[-1], ensure_ascii=False))
    final_reply = call_llm(messages, TOOLS)
    print("最终回答：\n" + (final_reply.get("content") or ""))


if __name__ == "__main__":
    main()
```

---

## 3. 在 PowerShell 中运行并观察

打开 VS Code 内置的 PowerShell 终端，填入你的模型密钥和模型名并运行：

```powershell
$env:OPENAI_API_KEY="你的密钥"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:MINIPI_MODEL="你的模型名"
python lesson1_tool_call.py
```

观察终端打印的三段内容：
1. 第 1 轮里，模型返回的 `content` 通常是 `null` 或空字符串，而 `tool_calls` 数组里包含了一个 `id` 和 `function.name = "get_local_info"`；
2. 本地执行后，终端打印出你电脑的真实时间和文件名；
3. 第 2 轮里，模型不再返回 `tool_calls`，而是用自然语言准确汇报了刚才查到的时间和文件。

---

## 4. 动手做个小实验（验证因果）

把 `get_local_info()` 里的返回值临时改成 `"当前时间：2099-01-01，文件只有秘密.txt"`，再跑一遍 `python lesson1_tool_call.py`。先检查打印出来的 `tool_call_id` 是否和第一轮的 `id` 相同，再看第二轮回答是否采用了你提供的日期与文件名。模型可能用不同的措辞。若第 1 轮直接回答，请确认所选模型支持工具调用；若请求返回 401，先核对密钥和服务地址。

---

下一课：[第 02 课：单工具（Shell）Loop Agent](./02-shell-loop-agent.md)
