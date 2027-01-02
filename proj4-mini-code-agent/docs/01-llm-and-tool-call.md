# 第 01 课 · 第一次工具调用

[课程目录](README.md) · [下一课](02-shell-loop-agent.md)

**离线演示**　打开 [01_tool_call.py](../examples/01_tool_call.py)，点击「运行 Python 文件」。对比读取请求和工具回执的 ID，再看第二轮答复引用的文件内容。

打开一份文件需要几轮对话，可以用现成项目观察。动手写脚本时，我们把工具换成 `get_local_info`，让它返回本机时间和当前文件夹里的文件名。

把脚本放在自己的练习文件夹里，例如 `D:\my-agent-py\lesson1_tool_call.py`。下面的离线演示在课程成品目录运行。

## 在屏幕上对照请求和回执

想看每轮的完整消息清单，可以运行成品项目的 [main.py](../main.py)。演示模型固定请求读取 README，读出的内容来自本机。

在第二轮输出里找到 `assistant(calls:read id=…)` 和 `tool:read id=…`。它们应当有相同的 ID。把回复中的第一行和左侧资源管理器里的 `README.md` 对照，就能确认助手拿到了哪个文件。

## 1. 一次工具调用的两轮对话

模型给出函数名和参数，Python 在本机执行函数，把结果带到第二轮。下面的脚本只演示单个调用，处理同一轮里的多个调用见[第 02 课](02-shell-loop-agent.md)。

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

    # 调用请求在历史中的位置应紧挨着对应的工具结果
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

## 3. 运行自己的脚本

在 VS Code 的「文件 → 打开文件夹」里选中练习文件夹。脚本会把本机时间和当前目录的文件名发给模型服务，建议只放练习材料。没有可用服务时，可直接做[第 02 课](02-shell-loop-agent.md)的离线测试。

<details>
<summary>连接模型服务并运行脚本</summary>

选择「终端 → 新建终端」，在 PowerShell 里填入服务提供的基础地址、密钥和模型名。

```powershell
$env:OPENAI_API_KEY="你的密钥"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:MINIPI_MODEL="你的模型名"
python lesson1_tool_call.py
```

</details>

观察终端打印的三段内容：
1. 第 1 轮里，模型返回的 `content` 通常是 `null` 或空字符串，而 `tool_calls` 数组里包含了一个 `id` 和 `function.name = "get_local_info"`；
2. 本地执行后，终端打印出你电脑的真实时间和文件名；
3. 第 2 轮里，模型不再返回 `tool_calls`，而是用自然语言准确汇报了刚才查到的时间和文件。

---

## 4. 动手做个小实验（验证因果）

把 `get_local_info()` 的返回值临时改成 `"当前时间：2099-01-01，文件只有秘密.txt"`，在原终端里按向上键调出刚才的运行命令，按回车。对照两轮的 ID 以及最终回答里的日期和文件名。第 1 轮直接回答时，检查模型是否支持工具调用。如果收到 401，核对密钥和服务地址。

---

下一课：[第 02 课：单工具（Shell）Loop Agent](./02-shell-loop-agent.md)
