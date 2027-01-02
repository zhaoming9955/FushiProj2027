# 第 02 课 · 把工具调用写成循环

[课程目录](README.md) · [上一课](01-llm-and-tool-call.md) · [下一课](03-streaming-and-retry.md)

**离线演示**　打开 [02_agent_loop.py](../examples/02_agent_loop.py)，点击「运行 Python 文件」。同一项旧版网址测试跑两遍。上限为 1 轮时停在 `limit`，放宽到 2 轮后，模型收到结果并返回 `complete`。

上一课用两次请求完成一次工具调用。修改代码时，模型可能需要读文件、跑测试、根据错误修改和复测。重复工作由 `run_agent` 负责。

1. **收到调用就执行。** 模型返回 `tool_calls` 时，程序逐个执行工具，把调用和结果一起交给下一轮。模型给出普通回复，或者到达轮数上限时，循环停止。
2. **接入命令行。** 把上节课查询时间和目录的函数换成 `shell`。脚本模型用于验证循环，接入真实模型后的改码练习在副本里完成。

| 第 01 课（`lesson1_tool_call.py`） | 第 02 课拆成的新模块 | 分工 |
| --- | --- | --- |
| `TOOLS` 列表 + `get_local_info()` 函数 | `mini_pi/tools_shell.py` 中的 `Tool` 和 `create_shell_tool` | 把“给模型看的说明书”和“本地执行的函数”绑在同一个对象里，避免工具一多就对不上号 |
| `main()` 里手写的两轮 `call_llm` | `mini_pi/agent.py` 中的 `execute_tool_call` 和 `run_agent` | 变成 `for` 循环，让模型在轮数上限内继续调用工具，并接住工具报错不让程序崩溃 |
| `call_llm()` + 顶部 3 个全局变量 | `mini_pi/llm.py` 中的 `build_payload` 和 `OpenAICompatibleLLM` | 把模型配置封装成类，方便后面换模型、加流式输出（第 03 课）和写离线单元测试 |
| 直接运行 `lesson1_tool_call.py` | `tests/test_agent.py` + `demo_lesson2.py` | 前者离线检查主循环，后者用真实模型在 `playground/` 做修改练习 |

**本课产出文件**（在 VS Code 中新建 `mini_pi/` 和 `tests/` 文件夹）：
- 新建 `.gitignore`
- 新建 `mini_pi/__init__.py`（空文件即可，用来标识 Python 包）
- 新建 `mini_pi/tools_shell.py`
- 新建 `mini_pi/agent.py`
- 新建 `mini_pi/llm.py`（非流式基础版，第 03 课升级为流式与重试）
- 新建 `tests/test_agent.py`
- 新建 `demo_lesson2.py`（临时启动脚本，用来在 `playground/` 里跑真实模型）

---

## 1. 创建 `.gitignore` 与 `mini_pi/__init__.py`

1. 在项目根目录新建 `.gitignore`（防止把密钥文件、Python 缓存和临时练习目录误提交到 Git）：
   ```gitignore
   .mini-pi-py/
   .env
   .env.*
   __pycache__/
   *.pyc
   playground/
   ```
2. 新建文件夹 `mini_pi`，在里面新建一个**空文件** `mini_pi/__init__.py`。
   - 空的 `__init__.py` 把目录标为普通 Python 包，可以在包内相对导入，也方便其他模块引用。

---

## 2. 定义工具的形状（新建 `mini_pi/tools_shell.py`）

回忆第 01 课：我们把工具说明书写在一个叫 `TOOLS` 的列表里，又在别处写了一个 `def get_local_info()` 函数。只有一个工具时还好，但以后我们会有 `shell`、`read`、`write`、`edit` 四个工具，如果说明书和执行函数分开维护，很容易改了名字却忘了改另一边。

在 VS Code 左侧资源管理器中，右键 `mini_pi`，选择「新建文件」，命名为 `tools_shell.py`。`Tool` 类会把模型看到的工具说明和本地执行函数放在一起。

### 2.1 用 `@dataclass` 定义 `Tool` 的四个字段 `【动手实现】`

```python
"""Shell 工具与系统提示词拼装（Windows 下调用 PowerShell，Linux/macOS 下调用 Bash）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


# 【动手实现】工具统一结构
@dataclass
class Tool:
    """单个工具的统一结构：名称、说明、参数 Schema 与执行函数。"""

    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], str]
```

这段虽然短，但有几个 Python 基础薄弱的同学容易卡住的地方，我们逐个拆开看：

- **`from __future__ import annotations`** 延迟求值类型标注，方便在类定义中引用当前类。课程使用 Python 3.10 及以上版本，支持 `dict[str, Any]` 和 `str | None`。
- **`@dataclass`**：Python 标准库提供的装饰器。加上它之后，Python 会自动帮我们生成 `__init__` 构造方法——也就是说你不用手写 `def __init__(self, name, description, ...): self.name = name ...`，直接 `Tool(name=..., description=..., ...)` 就能创建对象。
- **四个字段的用途**
  1. `name: str`：工具的名字，比如 `"shell"`。模型想调它时，会在 `tool_calls` 里报这个名字；Python 收到后也靠这个名字去查找工具。
  2. `description: str`：写给大模型看的“使用说明”。模型看不到你的 Python 源码，它全靠这段中文判断“什么时候该用这个工具”。
  3. `parameters: dict[str, Any]`：写给大模型看的“参数说明书”（JSON Schema 格式），告诉模型这个工具需要哪些参数、哪些必填、每个参数是什么类型。
  4. `run: Callable[[dict[str, Any]], str]`：**真正干活的 Python 函数**。这个类型标注可以按中文这样读：
     - `Callable` = “可调用的东西（也就是函数）”
     - `[dict[str, Any]]` = “它接收 1 个参数，类型是字典（键是字符串，值可以是任意类型 `Any`）”
     - `str` = “它执行完后返回一个字符串（工具的输出结果）”

### 2.2 把工具转成大模型认识的格式：`to_openai_schema` `【动手实现】`

紧接着在 `Tool` 类里面加上这个方法：

```python
    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
```

- **衔接第 01 课**：对比第 01 课里手写的 `TOOLS` 列表，你会发现这个方法返回的字典结构一模一样！
- **发给模型的内容。** `to_openai_schema()` 把名称、描述和参数格式整理成可序列化的字典。执行函数 `self.run` 留在本机。

> 这里定义了工具接口。第 5 节可用回声工具验证循环，第 6 节再接入 Shell。

---

## 3. 同步代码里的回调

回调就是交给另一个函数、由它在合适的时机调用的函数。比如命令行界面需要显示工具进度，就把处理事件的函数作为 `on_event` 传给 `run_agent`。

- 工具开始运行时，`run_agent` 通过 `execute_tool_call` 发出 `tool.start` 事件。
- 工具返回后发出 `tool.end`，回调可以打印工具名和用时。把回调换成写日志的函数，主循环不用改。

这段代码是同步的。`llm.complete` 等模型返回，`subprocess.run` 等命令结束，当前步骤完成后才进入下一步。回调可以在等待过程中把进展通知界面，例如第 03 课收到一段文字就显示一段。

---

## 4. 实现 Agent 主循环（新建 `mini_pi/agent.py`）

核心引擎只有两个函数：`execute_tool_call` 和 `run_agent`，**全部建议动手实现**。我们把它拆成小块，逐段看懂再拼进 `mini_pi/agent.py`。

### 4.1 顶部导入与默认系统提示词

```python
"""Agent 核心循环：负责向模型提问、执行工具调用、回传结果并控制最大轮数。"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from .tools_shell import Tool

DEFAULT_SYSTEM_PROMPT = (
    "你是一个务实的终端编程助手。按需调用工具收集证据、修改文件并运行测试，严格依据真实工具输出汇报结果。"
)
```

- **`from .tools_shell import Tool`**：前面的点 `.` 表示“当前同一个包（`mini_pi` 文件夹）里”。这就是第 1 节建 `__init__.py` 的原因。
- **`DEFAULT_SYSTEM_PROMPT`**：如果调用 `run_agent` 时没有特意传 `system` 参数，就用这段兜底的系统提示词。

---

### 4.2 函数 1：`execute_tool_call` `【动手实现】`

这个函数负责把模型发来的一条调用请求，变成一条 `role: "tool"` 的结果消息。它一共干三件事，我们拆成 3 小块来看。

#### 块 A：参数签名、拆出调用信息、开始计时

```python
# 【动手实现】执行单次工具调用，失败时将报错信息包装为 tool 消息回传给模型
def execute_tool_call(
    call: dict[str, Any],
    tools: dict[str, Tool],
    turn: int,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    call_id = call.get("id", "")
    fn = call.get("function") or {}
    name = fn.get("name", "")
    raw_args = fn.get("arguments") or "{}"

    started = time.perf_counter()
    if on_event:
        on_event({"kind": "tool.start", "turn": turn, "name": name, "id": call_id, "arguments": raw_args})
```

逐个看里面的细节：
- **不常见的参数标注 `on_event: Callable[[dict[str, Any]], None] | None = None`**：
  - 拆开读：`on_event` 可以是一个“接收字典、没有返回值（`None`）的回调函数”，也可以是 `None`（不传时默认就是 `None`）。
  - 所以后面每次调用前都要写 `if on_event:`，防止没传回调时调用 `None(...)` 报错。
- **`call` 的字段与第 01 课相同。**
  - 第 01 课你打印过模型返回的 `tool_calls`，里面每一项 `call` 长这样：
    ```json
    {
      "id": "call_1",
      "type": "function",
      "function": {
        "name": "shell",
        "arguments": "{\"command\": \"dir\"}"
      }
    }
    ```
  - `call_id`：这次调用的唯一编号，回传结果时必须原样带上，模型才能对上号。
  - `name`：模型想调用的工具名。
  - `raw_args` 保存参数。接口的 `arguments` 是 JSON 字符串，调用 `json.loads` 后才能按字段名取值。
- **空值处理。** `call.get("function") or {}` 同时处理缺失的键和空值。
  - 如果字典里压根没有 `"function"` 键，两者效果一样；但如果服务端返回了 `{"function": null}`（在 Python 里就是 `None`），`.get("function", {})` 会返回 `None`，紧接着 `fn.get(...)` 就会崩。写成 `or {}` 可以在值是 `None` 时也安全兜底成空字典。`raw_args` 写成 `or "{}"` 也是同一个道理。
- **`time.perf_counter()`**：Python 标准库里的高精度计时器，用来算这次工具执行花了多少毫秒。
- **`tool.start` 事件字典的字段**：
  - `kind`：事件类型名，这里是 `"tool.start"`，方便接收方用 `if event["kind"] == ...` 区分；
  - `turn`：当前是第几轮循环；
  - `name` / `id` / `arguments`：正在调哪个工具、编号是什么、传了什么原始参数。

#### 块 B：查找工具、解析参数并执行（核心容错逻辑）

```python
    error = False
    try:
        tool = tools.get(name)
        if tool is None:
            raise ValueError(f"未注册的工具：{name}")
        parsed_args = json.loads(raw_args)
        if not isinstance(parsed_args, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        output = tool.run(parsed_args)
    except Exception as exc:  # noqa: BLE001
        error = True
        output = f"错误：{exc}"
```

工具名拼错、JSON 无法解析或者执行函数抛出异常时，程序把错误写成一条工具结果，下一轮可以根据这条消息调整参数。测试命令本身返回非零退出码时，`shell` 正常返回带退出码的文本。日志里看到“工具成功”，仍要打开输出核对测试结果。
- 另外注意 `if not isinstance(parsed_args, dict):`：因为 `json.loads("123")` 或 `json.loads("[1, 2]")` 都是合法 JSON，但工具期望的是按键名取值的对象（字典），所以必须多校验一步。

#### 块 C：结束计时、发结束事件、返回标准 `tool` 消息

```python
    ms = round((time.perf_counter() - started) * 1000)
    if on_event:
        on_event({"kind": "tool.end", "turn": turn, "name": name, "id": call_id, "error": error, "ms": ms})

    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": output,
    }
```

- `tool.end` 事件多带了两个字段：`error`（布尔值，是否出错）和 `ms`（耗时毫秒数），用来给终端打印 `(成功, 42ms)` 或 `(失败, 5ms)`。
- 最后返回的 4 个字段和第 01 课完全一致：
  - `role`: 固定为 `"tool"`，告诉模型这是一条工具执行结果；
  - `tool_call_id`: 必须和前面 `call["id"]` 一模一样，否则模型接口会直接拒收请求；
  - `name`: 工具名；
  - `content`: 工具输出的文本（或者报错信息）。

---

### 4.3 函数 2：`run_agent` `【动手实现】`

接下来看整个 Agent 最核心的循环函数 `run_agent`，我们把它拆成 4 小块。

#### 块 A：9 个参数各自干什么用？

```python
# 【动手实现】Agent 核心循环
def run_agent(
    llm: Any,
    prompt: str,
    tools: dict[str, Tool],
    history: list[dict[str, Any]] | None = None,
    system: str = DEFAULT_SYSTEM_PROMPT,
    max_turns: int = 12,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
    prepare_messages: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
```

参数看着多，其实分成 3 组就非常清楚：

1. **必填的 3 个核心原料**：
   - `llm`：大模型客户端对象（只要它有 `.complete(...)` 方法就行，所以测试时可以传 `FakeLLM`，实战时传 `OpenAICompatibleLLM`）。
   - `prompt`：用户这一轮新说的话。
   - `tools`：可用工具字典，键是工具名、值是 `Tool` 对象，例如 `{"shell": shell_tool}`。
2. **可选的 3 个运行配置**：
   - `history`：之前的对话历史，默认 `None`（新对话没有历史）。
   - `system`：系统提示词，不传就用 `DEFAULT_SYSTEM_PROMPT`。
   - `max_turns` 限制主循环轮数，默认 `12`。同一条模型回复里可以有多次工具调用，程序按顺序执行。
3. **可选的 3 个回调函数（留给外层和后续课程的扩展口）**：
   - `on_event`：过程事件广播员（本课就用来在终端打印工具开始/结束日志）。
   - `on_batch` 在提交一批消息时调用，第 05 课会用它保存会话。
   - `prepare_messages` 负责整理本轮发给模型的历史，第 06 课会用它折叠较早的长输出。

> 两个回调都是可选项。这里不传也可以完成回声测试。

#### 块 B：初始化历史列表与内部函数 `commit_batch`

```python
    messages: list[dict[str, Any]] = list(history or [])
    tool_schemas = [tool.to_openai_schema() for tool in tools.values()]

    def commit_batch(batch: list[dict[str, Any]]) -> None:
        if on_batch:
            on_batch(batch)
        messages.extend(batch)
```

这里有 3 个很实用的 Python 写法：
- **新会话的历史列表。**
  - 默认值使用 `None`，避免以后直接修改可变默认值时把不同会话的消息混在一起。
  - `list(...)` 创建新列表，追加消息不会改变调用方列表的长度。它只做浅拷贝，两边仍然引用同一批消息字典。直接修改已有字典的 `content`，另一边也会看到变化。
- **列表推导式 `[tool.to_openai_schema() for tool in tools.values()]`**：把所有工具的说明书一次性提取出来，循环里每轮直接复用，不用每轮重复算。
- **内部函数 `commit_batch(batch)`**：定义在 `run_agent` 里面的小帮手，可以直接访问外层的 `on_batch` 和 `messages`。
  - 调用 `on_batch(batch)` 成功后才执行 `messages.extend(batch)`。回调抛出异常时，本地列表不会添加这批消息。磁盘尾行的异常恢复见第 05 课。

#### 块 C：核心 `for` 循环（发给模型 → 决定结束还是调工具）

```python
    try:
        commit_batch([{"role": "user", "content": prompt}])

        for turn in range(1, max_turns + 1):
            visible = prepare_messages(list(messages)) if prepare_messages else list(messages)
            if on_event:
                on_event({"kind": "turn.start", "turn": turn, "messages": visible})

            on_text = (
                (lambda chunk: on_event({"kind": "text.delta", "turn": turn, "text": chunk}))
                if on_event
                else None
            )
            reply = llm.complete(system=system, messages=visible, tools=tool_schemas, on_text=on_text)
            calls = reply.get("tool_calls") or []

            if not calls:
                commit_batch([reply])
                if on_event:
                    on_event({"kind": "run.end", "status": "complete"})
                return {"status": "complete", "text": reply.get("content", ""), "messages": messages}

            batch: list[dict[str, Any]] = [reply]
            for call in calls:
                batch.append(execute_tool_call(call, tools, turn, on_event))
            commit_batch(batch)
```

下面四处决定了模型能看到的消息以及循环何时结束。

1. **`visible = prepare_messages(list(messages)) if prepare_messages else list(messages)`**
   - `list(messages)` 只复制列表，追加或删除元素不会改变原列表，里面的消息字典仍然共享。第 06 课改写工具结果时会新建字典，以免改动历史记录。
2. **把文字片段转成交互事件**
   - 下方代码与 `on_text` 的条件表达式等价。
     ```python
     if on_event:
         def on_text(chunk):
             on_event({"kind": "text.delta", "turn": turn, "text": chunk})
     else:
         on_text = None
     ```
   - `llm.complete` 收到文字片段时调用 `on_text(chunk)`，这里为它补上 `turn` 和 `text.delta` 事件类型，再交给界面处理。
   - 本课的 `llm.py` 还是非流式版，暂时不会调用 `on_text`；到了第 03 课开启流式输出后，这个转接头立刻就能把文字逐字送到终端。
3. **`if not calls:`（循环出口）**
   - 模型没有提出工具调用时，程序提交本次回复，发出 `run.end` 事件并返回。是否真的完成任务，还要对照输出和测试。
4. **把一次回复和它的全部工具结果放在同一个批次。**
   - 每个请求都对应一条带有相同 ID 的工具消息。后面按批次压缩时，这种分组能保留完整的请求和结果。

#### 块 D：达到轮数上限与异常处理

```python
        if on_event:
            on_event({"kind": "run.end", "status": "limit"})
        return {"status": "limit", "text": "达到最大模型思考轮数上限", "messages": messages}
    except Exception as exc:  # noqa: BLE001
        if on_event:
            on_event({"kind": "run.end", "status": "error", "error": str(exc)})
        return {"status": "error", "text": str(exc), "messages": messages}
```

- 如果 `for` 循环跑满 12 轮还没走 `if not calls:` 返回，就会落到这里，返回 `status: "limit"`。
- 如果中间发生无法靠工具兜底的致命错误（比如 API 密钥填错返回 401、断网等），最外层 `except` 会接住它，发出 `run.end` 事件，返回 `status: "error"` 和报错文本，而不是把堆栈直接砸在用户脸上。

**附：`run_agent` 返回字典的 3 个字段速查**
- `status`：本次运行的结束状态，只有三种值——`"complete"`（正常答完）、`"limit"`（超过最大轮数）、`"error"`（发生未恢复异常）。
- `text`：给用户看的最终文本（正常时是模型回复，超限时是提示语，出错时是错误原因）。
- `messages`：本次对话结束后的完整消息列表。

**附：`on_event` 会广播的 5 种事件速查**
- `turn.start`：新一轮请求发出前（带 `turn`、`messages`）
- `text.delta`：模型流式吐出一段文字时（带 `turn`、`text`，第 03 课启用）
- `tool.start`：开始执行某个工具前（带 `turn`、`name`、`id`、`arguments`）
- `tool.end`：工具执行结束时（带 `turn`、`name`、`id`、`error`、`ms`）
- `run.end`：整个 `run_agent` 结束时（带 `status`，出错时额外带 `error`）

<details>
<summary>展开查看 mini_pi/agent.py 完整代码（方便核对缩进与拼接）</summary>

```python
"""Agent 核心循环：负责向模型提问、执行工具调用、回传结果并控制最大轮数。"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from .tools_shell import Tool

DEFAULT_SYSTEM_PROMPT = (
    "你是一个务实的终端编程助手。按需调用工具收集证据、修改文件并运行测试，严格依据真实工具输出汇报结果。"
)


# 【动手实现】执行单次工具调用，失败时将报错信息包装为 tool 消息回传给模型
def execute_tool_call(
    call: dict[str, Any],
    tools: dict[str, Tool],
    turn: int,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    call_id = call.get("id", "")
    fn = call.get("function") or {}
    name = fn.get("name", "")
    raw_args = fn.get("arguments") or "{}"

    started = time.perf_counter()
    if on_event:
        on_event({"kind": "tool.start", "turn": turn, "name": name, "id": call_id, "arguments": raw_args})

    error = False
    try:
        tool = tools.get(name)
        if tool is None:
            raise ValueError(f"未注册的工具：{name}")
        parsed_args = json.loads(raw_args)
        if not isinstance(parsed_args, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        output = tool.run(parsed_args)
    except Exception as exc:  # noqa: BLE001
        error = True
        output = f"错误：{exc}"

    ms = round((time.perf_counter() - started) * 1000)
    if on_event:
        on_event({"kind": "tool.end", "turn": turn, "name": name, "id": call_id, "error": error, "ms": ms})

    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": output,
    }


# 【动手实现】Agent 核心循环
def run_agent(
    llm: Any,
    prompt: str,
    tools: dict[str, Tool],
    history: list[dict[str, Any]] | None = None,
    system: str = DEFAULT_SYSTEM_PROMPT,
    max_turns: int = 12,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
    prepare_messages: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = list(history or [])
    tool_schemas = [tool.to_openai_schema() for tool in tools.values()]

    def commit_batch(batch: list[dict[str, Any]]) -> None:
        if on_batch:
            on_batch(batch)
        messages.extend(batch)

    try:
        commit_batch([{"role": "user", "content": prompt}])

        for turn in range(1, max_turns + 1):
            visible = prepare_messages(list(messages)) if prepare_messages else list(messages)
            if on_event:
                on_event({"kind": "turn.start", "turn": turn, "messages": visible})

            on_text = (
                (lambda chunk: on_event({"kind": "text.delta", "turn": turn, "text": chunk}))
                if on_event
                else None
            )
            reply = llm.complete(system=system, messages=visible, tools=tool_schemas, on_text=on_text)
            calls = reply.get("tool_calls") or []

            if not calls:
                commit_batch([reply])
                if on_event:
                    on_event({"kind": "run.end", "status": "complete"})
                return {"status": "complete", "text": reply.get("content", ""), "messages": messages}

            batch: list[dict[str, Any]] = [reply]
            for call in calls:
                batch.append(execute_tool_call(call, tools, turn, on_event))
            commit_batch(batch)

        if on_event:
            on_event({"kind": "run.end", "status": "limit"})
        return {"status": "limit", "text": "达到最大模型思考轮数上限", "messages": messages}
    except Exception as exc:  # noqa: BLE001
        if on_event:
            on_event({"kind": "run.end", "status": "error", "error": str(exc)})
        return {"status": "error", "text": str(exc), "messages": messages}
```

</details>

---

## 5. 用回声工具检验第二轮消息（新建 `tests/test_agent.py`）

这里用两个离线测试检查消息传递和轮数上限。

### 5.1 测试 1：验证完整的两轮工具调用闭环

```python
import unittest
from typing import Any

from mini_pi.agent import run_agent
from mini_pi.tools_shell import Tool


class TestAgentLoop(unittest.TestCase):
    def test_two_turn_tool_loop(self) -> None:
        seen_roles: list[list[str]] = []

        echo_tool = Tool(
            name="echo",
            description="原样返回输入文本",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            run=lambda args: f"回声：{args['text']}",
        )

        class FakeLLM:
            def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                seen_roles.append([m["role"] for m in messages])
                last = messages[-1]
                if last["role"] == "tool":
                    self.assert_id = last["tool_call_id"]
                    return {"role": "assistant", "content": f"收到：{last['content']}"}
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "echo", "arguments": '{"text":"你好"}'}}
                    ],
                }

        llm = FakeLLM()
        result = run_agent(llm=llm, prompt="请测试 echo", tools={"echo": echo_tool})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["text"], "收到：回声：你好")
        self.assertEqual(llm.assert_id, "call-1")
        self.assertEqual(seen_roles, [["user"], ["user", "assistant", "tool"]])
```

看懂这段测试里的 3 个关键点：
- **`run=lambda args: f"回声：{args['text']}"`**：用 `lambda` 现场造了一个极简的执行函数，省得单独写 `def echo(args): ...`。
- **脚本模型的接口。** `FakeLLM` 提供与真实客户端相同的 `complete` 方法。第 1 轮请求调用 `echo`，第 2 轮核对工具结果并给出答复。
- **四行断言的作用**
  1. 最终状态确实是 `"complete"`；
  2. 工具真的被执行了，而且结果确实传回了第 2 轮；
  3. `tool_call_id` 确实原样回传了 `"call-1"`；
  4. 第 1 轮发给模型的角色顺序是 `["user"]`，第 2 轮变成了 `["user", "assistant", "tool"]`（顺序错一点，真实模型接口就会报错）。

### 5.2 测试 2：验证 `max_turns` 防死循环

在 `TestAgentLoop` 类中继续添加第二个测试方法和底部入口：

```python
    def test_max_turns_limit(self) -> None:
        noop = Tool(name="noop", description="返回 ok", parameters={"type": "object", "properties": {}}, run=lambda _: "ok")
        turns = 0

        class LoopLLM:
            def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                nonlocal turns
                turns += 1
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"c-{turns}", "type": "function", "function": {"name": "noop", "arguments": "{}"}}],
                }

        result = run_agent(llm=LoopLLM(), prompt="一直调用", tools={"noop": noop}, max_turns=3)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(turns, 3)


if __name__ == "__main__":
    unittest.main()
```

两个小语法点：
- **`lambda _: "ok"`**：下划线 `_` 是 Python 里的常见习惯，表示“这里必须接收一个参数（`args`），但函数体里用不到它”。
- **`nonlocal turns`**：`turns` 定义在外层的 `test_max_turns_limit` 函数里，我们在内层方法 `complete` 中想修改它（`turns += 1`）。如果不写 `nonlocal turns`，Python 会以为你要在 `complete` 内部新建一个同名的局部变量 `turns`，结果还没赋值就做 `+= 1`，直接报 `UnboundLocalError`。加上 `nonlocal` 就是明确告诉 Python：“我要改外层那个 `turns`”。

<details>
<summary>展开查看 tests/test_agent.py 完整代码</summary>

```python
import unittest
from typing import Any

from mini_pi.agent import run_agent
from mini_pi.tools_shell import Tool


class TestAgentLoop(unittest.TestCase):
    def test_two_turn_tool_loop(self) -> None:
        seen_roles: list[list[str]] = []

        echo_tool = Tool(
            name="echo",
            description="原样返回输入文本",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            run=lambda args: f"回声：{args['text']}",
        )

        class FakeLLM:
            def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                seen_roles.append([m["role"] for m in messages])
                last = messages[-1]
                if last["role"] == "tool":
                    self.assert_id = last["tool_call_id"]
                    return {"role": "assistant", "content": f"收到：{last['content']}"}
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "echo", "arguments": '{"text":"你好"}'}}
                    ],
                }

        llm = FakeLLM()
        result = run_agent(llm=llm, prompt="请测试 echo", tools={"echo": echo_tool})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["text"], "收到：回声：你好")
        self.assertEqual(llm.assert_id, "call-1")
        self.assertEqual(seen_roles, [["user"], ["user", "assistant", "tool"]])

    def test_max_turns_limit(self) -> None:
        noop = Tool(name="noop", description="返回 ok", parameters={"type": "object", "properties": {}}, run=lambda _: "ok")
        turns = 0

        class LoopLLM:
            def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text=None):
                nonlocal turns
                turns += 1
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"c-{turns}", "type": "function", "function": {"name": "noop", "arguments": "{}"}}],
                }

        result = run_agent(llm=LoopLLM(), prompt="一直调用", tools={"noop": noop}, max_turns=3)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(turns, 3)


if __name__ == "__main__":
    unittest.main()
```

</details>

打开[测试视图](README.md#在编辑器里运行测试)，展开 `tests`，点击 `test_agent.py` 旁的运行按钮。

测试中的 `FakeLLM` 第一次请求 `echo`，第二次从 `tool` 消息读回“回声：你好”。你可以试着把第二轮期望的角色顺序调换一下再跑，观察哪条断言失败，再改回来。

---

## 6. 接入真实 Shell（补充 `mini_pi/tools_shell.py`）

主循环已经通过测试，现在回到 `mini_pi/tools_shell.py`，把真正的 PowerShell / Bash 执行能力接进去。

在 `mini_pi/tools_shell.py` 的 `from __future__ import annotations` 下方补充导入。
```python
import os
import subprocess
from pathlib import Path
```

> **注意**：`cwd` 是命令的起始目录；PowerShell 仍有当前用户的文件权限。请在只放练习文件的 `playground` 中做后面的修错实验。

下面 4 个函数，前两个是系统底层细节，标为 `【直接复制 · 了解原理即可】`；后两个是业务核心，标为 `【动手实现】`。我们逐块看懂它们在干什么。

### 6.1 环境变量白名单：`pick_safe_env()` `【直接复制 · 了解原理即可】`

```python
# 【直接复制 · 了解原理即可】环境变量白名单，防止子进程泄露 API Key
SAFE_ENV_KEYS = {
    "path", "pathext", "systemroot", "systemdrive", "comspec", "windir",
    "temp", "tmp", "tmpdir", "home", "homedrive", "homepath",
    "userprofile", "appdata", "localappdata", "programfiles", "programfiles(x86)",
    "pythonpath", "lang",
}


def pick_safe_env() -> dict[str, str]:
    """只透传白名单环境变量，避免子进程意外打印 OPENAI_API_KEY。"""
    clean: dict[str, str] = {}
    for key, value in os.environ.items():
        lower = key.lower()
        if lower in SAFE_ENV_KEYS or lower.startswith("lc_"):
            clean[key] = value
    return clean
```

- **缩小继承范围。** 子进程通常会继承主进程的环境变量。这里传入筛选过的变量，避免把 `OPENAI_API_KEY` 直接带给 Shell。某些依赖额外环境变量的程序仍可能运行失败。
- **变量名比较。** Windows 的 `Path` 和 `PATH` 表示同一个变量，这里统一转为小写比较。

### 6.2 执行单条命令：`run_shell_command(...)` `【直接复制 · 了解原理即可】`

```python
# 【直接复制 · 了解原理即可】跨平台执行单条命令，带超时保护与输出截断
def run_shell_command(
    cwd: Path,
    command: str,
    timeout: int = 30,
    max_bytes: int = 24 * 1024,
) -> str:
    """在指定工作区执行一条 Shell 命令，捕获退出码与合并输出，超长自动截断。"""
    is_windows = os.name == "nt"
    if is_windows:
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        argv = ["/bin/bash", "-c", command]

    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            env=pick_safe_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        raw = completed.stdout or b""
        truncated = len(raw) > max_bytes
        text = raw[:max_bytes].decode("utf-8", errors="replace")
        suffix = f"\n[输出超过 {max_bytes // 1024} KiB，已截断]" if truncated else ""
        return f"退出码 {completed.returncode}\n{text}{suffix}"
    except subprocess.TimeoutExpired as err:
        raw = (err.stdout or b"")[:max_bytes]
        text = raw.decode("utf-8", errors="replace")
        raise RuntimeError(f"命令执行超时（>{timeout}s）\n{text}") from err
```

这段里有很多不常见的 `subprocess.run` 参数，逐一解释为什么要这么传：
- **`os.name == "nt"`**：Python 里判断当前是不是 Windows 系统的标准写法。
- **`-NoProfile` / `-NonInteractive`**：启动 PowerShell 时不加载用户的个人配置文件（启动更快，输出更干净），也不弹窗等待人工交互。
- **`cwd=str(cwd)`** 让子进程从练习目录开始执行。命令仍然拥有当前用户的文件权限。
- **`env=pick_safe_env()`**：传入刚才过滤好的安全环境变量。
- **`stdout=subprocess.PIPE` 和 `stderr=subprocess.STDOUT`** 把标准输出和标准错误合并起来，工具结果里能读到测试失败的报错。
- **`timeout=timeout`（默认 30 秒）**：因为 `subprocess.run` 是**同步阻塞**的，如果模型不小心跑了个永远不会停的命令（比如启动了一个常驻服务或死循环脚本），没有超时整个 Agent 就会永远卡死。超时后会抛出 `subprocess.TimeoutExpired`，我们把超时前已经输出的内容带上，再 `raise RuntimeError(...) from err`（`from err` 的作用是保留原始异常信息，方便排错），然后外层的 `execute_tool_call` 会接住它并告诉模型“这条命令超时了”。
- **`check=False`**：命令返回非零退出码（比如单元测试失败时退出码是 `1`）时，不要让 `subprocess.run` 自己抛异常，而是正常把 `completed.returncode` 和输出一起返回给模型——对 Coding Agent 来说，“跑测试失败”是正常的排查步骤。
- **输出截断。** `subprocess.run` 收集完输出后，返回给模型的内容最多取前 24 KiB，解码时用占位符替换无效字节。这只限制传回的正文长度，子进程运行时仍可能占用较多内存。

### 6.3 包装成 `Tool` 对象：`create_shell_tool(root)` `【动手实现】`

```python
# 【动手实现】包装成 shell 工具
def create_shell_tool(root: Path) -> Tool:
    """创建绑定在工作区根目录的 shell 工具。"""
    shell_name = "PowerShell" if os.name == "nt" else "Bash"

    def run(args: dict[str, Any]) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("缺少必填参数：command")
        timeout = int(args.get("timeout", 30))
        return run_shell_command(root, command, timeout=timeout)

    return Tool(
        name="shell",
        description=f"在当前工作区执行 {shell_name} 命令，返回退出码与输出，可用于查目录、搜索文本或运行测试。",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": f"要执行的 {shell_name} 命令"},
                "timeout": {"type": "integer", "description": "超时秒数（默认 30）"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        run=run,
    )
```

这里有两处非常值得看懂：
1. **内部函数 `run(args)` 与闭包**
   - `Tool.run` 规定执行函数只能接收 1 个参数 `args`（模型传来的参数字典），但 `run_shell_command` 还需要知道工作区目录 `root`。
   - 我们把 `def run(args)` 写在 `create_shell_tool(root)` 里面，即使 `create_shell_tool` 执行完了，返回的 `run` 函数依然“记住”了当时的 `root` 目录。这种“内层函数记住外层变量”的机制就叫**闭包（Closure）**。
2. **`parameters` 里每个字段给模型看的作用**：
   - `"type": "object"`：参数整体是一个 JSON 对象；
   - `"properties"`：声明支持两个字段——`command`（字符串）和 `timeout`（整数）；
   - `"required": ["command"]`：`command` 必填，`timeout` 可选；
   - `"additionalProperties": False`：告诉模型不要瞎编说明书里没列出来的多余参数。

### 6.4 拼装系统提示词：`build_system_prompt(...)` `【动手实现】`

```python
# 【动手实现】拼装系统提示词
def build_system_prompt(
    root: Path,
    shell_only: bool = False,
    skill_catalog: str = "",
) -> str:
    """组装系统提示词：告知工作区路径、Shell 环境，并按需附加 AGENTS.md 与 Skills 目录。"""
    if os.name == "nt":
        shell_hint = "Windows PowerShell（请使用标准 PowerShell 命令，避免 Linux 专用 heredoc 语法）"
    else:
        shell_hint = "Linux/macOS Bash"

    tool_hint = (
        "当前仅提供 shell 工具，请通过命令查看文件、修改代码并运行测试。"
        if shell_only
        else "查看和修改文件请优先使用 read / write / edit，执行搜索或运行测试请使用 shell。"
    )

    parts = [
        "你是一个务实的终端编程助手。",
        f"当前工作区目录：{root}",
        f"当前 Shell 环境：{shell_hint}",
        tool_hint,
        "工作原则：先收集真实文件内容或测试输出，再动手修改；修改后务必运行测试验证，严格依据工具输出汇报结果。",
    ]

    agents_file = root / "AGENTS.md"
    if agents_file.is_file():
        rules = agents_file.read_text(encoding="utf-8", errors="replace").strip()
        if rules:
            parts.append(f"以下是本项目根目录的 AGENTS.md 规则，请遵守：\n{rules[:6000]}")

    if skill_catalog.strip():
        parts.append(skill_catalog.strip())

    return "\n\n".join(parts)
```

- **告诉模型当前使用的 Shell。** Windows PowerShell 和 Bash 的命令写法不同，提示词会注明当前平台，以减少语法错误。
- **两个预留参数的用途**：
  - `shell_only`：本课只有 `shell` 工具，调用时传 `shell_only=True`；第 04 课加上 `read`/`write`/`edit` 后，传默认的 `False`。
  - `skill_catalog`：留给第 08 课（Skills 扩展）把技能目录拼进系统提示词。
- **`AGENTS.md`**：如果目标项目根目录放了项目规范文件 `AGENTS.md`，这里会自动读进来（最多截前 6000 字）并附在系统提示词后面。

<details>
<summary>展开查看 mini_pi/tools_shell.py 本节新增完整代码（追加到 Tool 类下方）</summary>

```python
# 【直接复制 · 了解原理即可】环境变量白名单，防止子进程泄露 API Key
SAFE_ENV_KEYS = {
    "path", "pathext", "systemroot", "systemdrive", "comspec", "windir",
    "temp", "tmp", "tmpdir", "home", "homedrive", "homepath",
    "userprofile", "appdata", "localappdata", "programfiles", "programfiles(x86)",
    "pythonpath", "lang",
}


def pick_safe_env() -> dict[str, str]:
    """只透传白名单环境变量，避免子进程意外打印 OPENAI_API_KEY。"""
    clean: dict[str, str] = {}
    for key, value in os.environ.items():
        lower = key.lower()
        if lower in SAFE_ENV_KEYS or lower.startswith("lc_"):
            clean[key] = value
    return clean


# 【直接复制 · 了解原理即可】跨平台执行单条命令，带超时保护与输出截断
def run_shell_command(
    cwd: Path,
    command: str,
    timeout: int = 30,
    max_bytes: int = 24 * 1024,
) -> str:
    """在指定工作区执行一条 Shell 命令，捕获退出码与合并输出，超长自动截断。"""
    is_windows = os.name == "nt"
    if is_windows:
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        argv = ["/bin/bash", "-c", command]

    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            env=pick_safe_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        raw = completed.stdout or b""
        truncated = len(raw) > max_bytes
        text = raw[:max_bytes].decode("utf-8", errors="replace")
        suffix = f"\n[输出超过 {max_bytes // 1024} KiB，已截断]" if truncated else ""
        return f"退出码 {completed.returncode}\n{text}{suffix}"
    except subprocess.TimeoutExpired as err:
        raw = (err.stdout or b"")[:max_bytes]
        text = raw.decode("utf-8", errors="replace")
        raise RuntimeError(f"命令执行超时（>{timeout}s）\n{text}") from err


# 【动手实现】包装成 shell 工具
def create_shell_tool(root: Path) -> Tool:
    """创建绑定在工作区根目录的 shell 工具。"""
    shell_name = "PowerShell" if os.name == "nt" else "Bash"

    def run(args: dict[str, Any]) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("缺少必填参数：command")
        timeout = int(args.get("timeout", 30))
        return run_shell_command(root, command, timeout=timeout)

    return Tool(
        name="shell",
        description=f"在当前工作区执行 {shell_name} 命令，返回退出码与输出，可用于查目录、搜索文本或运行测试。",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": f"要执行的 {shell_name} 命令"},
                "timeout": {"type": "integer", "description": "超时秒数（默认 30）"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        run=run,
    )


# 【动手实现】拼装系统提示词
def build_system_prompt(
    root: Path,
    shell_only: bool = False,
    skill_catalog: str = "",
) -> str:
    """组装系统提示词：告知工作区路径、Shell 环境，并按需附加 AGENTS.md 与 Skills 目录。"""
    if os.name == "nt":
        shell_hint = "Windows PowerShell（请使用标准 PowerShell 命令，避免 Linux 专用 heredoc 语法）"
    else:
        shell_hint = "Linux/macOS Bash"

    tool_hint = (
        "当前仅提供 shell 工具，请通过命令查看文件、修改代码并运行测试。"
        if shell_only
        else "查看和修改文件请优先使用 read / write / edit，执行搜索或运行测试请使用 shell。"
    )

    parts = [
        "你是一个务实的终端编程助手。",
        f"当前工作区目录：{root}",
        f"当前 Shell 环境：{shell_hint}",
        tool_hint,
        "工作原则：先收集真实文件内容或测试输出，再动手修改；修改后务必运行测试验证，严格依据工具输出汇报结果。",
    ]

    agents_file = root / "AGENTS.md"
    if agents_file.is_file():
        rules = agents_file.read_text(encoding="utf-8", errors="replace").strip()
        if rules:
            parts.append(f"以下是本项目根目录的 AGENTS.md 规则，请遵守：\n{rules[:6000]}")

    if skill_catalog.strip():
        parts.append(skill_catalog.strip())

    return "\n\n".join(parts)
```

</details>

---

## 7. 封装基础版大模型客户端（新建 `mini_pi/llm.py`）

第 01 课在模块顶部读取 `API_KEY`、`BASE_URL` 和 `MODEL` 等环境配置。这里把请求体的组装和发送分成两个部分。第 03 课再加入流式响应和重试。

### 7.1 构造请求体：`build_payload` `【动手实现】`

```python
"""第 02 课基础版大模型客户端（非流式，第 03 课升级为流式与重试）。"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable


# 【动手实现】构造请求体
def build_payload(
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
    }
    if tools:
        payload["tools"] = tools
    return payload
```

- **星号解包 `[{"role": "system", "content": system}, *messages]`**：把 `messages` 里的所有元素依次摊开，接在 `system` 消息后面组成一个新列表。
  - **为什么不把 `system` 直接存进 `messages` 历史里，而是每次发送时临时拼在最前面？** 因为系统提示词可能随工作区状态变化（比如加了 `AGENTS.md` 或换了模式），不存进对话历史，既不会重复占用磁盘，又能随时生效。
- **`if tools:`**：部分兼容 OpenAI 的服务在收到 `"tools": []`（空列表）时会报错，所以只在确实有工具时才附带 `tools` 字段。

### 7.2 客户端类：`OpenAICompatibleLLM` `【动手实现】`

```python
# 【动手实现】非流式模型客户端
class OpenAICompatibleLLM:
    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1") -> None:
        self.name = model
        self.api_key = api_key
        self.url = f"{base_url.rstrip('/')}/chat/completions"

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        payload = build_payload(self.name, system, messages, tools)
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        message = data["choices"][0]["message"]
        reply: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            reply["tool_calls"] = message["tool_calls"]
        return reply
```

- **为什么封装成类？** 把 `model`、`api_key`、`url` 存成实例属性，以后调用 `llm.complete(...)` 时就不用每次都传一遍密钥和地址，而且方法和前面测试里的 `FakeLLM.complete(...)` 保持完全一致，随时可替换。
- **为什么 `complete` 接收了 `on_text` 参数却没在函数体里用到？** 这是为了和 `run_agent` 的调用签名对齐。第 03 课升级为流式输出时，我们只需要改 `llm.py`，`agent.py` 一行都不用动。
- **最后 4 行为什么重新拼了一遍 `reply` 字典，而不像第 01 课那样直接 `return message`？** 不同厂商的兼容接口有时会在 `message` 里夹带额外字段（或把 `content` 返回成 `None`）。这里只保留干净的 `role`、`content`（保证是字符串）和按需附带的 `tool_calls`，后面保存历史和再次回传时更稳妥。

<details>
<summary>展开查看 mini_pi/llm.py 完整代码</summary>

```python
"""第 02 课基础版大模型客户端（非流式，第 03 课升级为流式与重试）。"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable


# 【动手实现】构造请求体
def build_payload(
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
    }
    if tools:
        payload["tools"] = tools
    return payload


# 【动手实现】非流式模型客户端
class OpenAICompatibleLLM:
    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1") -> None:
        self.name = model
        self.api_key = api_key
        self.url = f"{base_url.rstrip('/')}/chat/completions"

    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        payload = build_payload(self.name, system, messages, tools)
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        message = data["choices"][0]["message"]
        reply: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            reply["tool_calls"] = message["tool_calls"]
        return reply
```

</details>

---

## 8. 在真实工作区用单工具 `shell` 修一个 Bug

现在把前面 3 个模块拼起来，让 Agent 在一个故意埋了 Bug 的练习目录里实战一次。

在 VS Code 中新建文件夹 `playground/`，放入两个文件：
1. `playground/math_demo.py`（故意把加法写成了减法）：
   ```python
   def add(a: int, b: int) -> int:
       return a - b
   ```
2. `playground/test_math.py`：
   ```python
   import unittest
   from math_demo import add

   class TestMath(unittest.TestCase):
       def test_add(self):
           self.assertEqual(add(2, 3), 5)

   if __name__ == "__main__":
       unittest.main()
   ```
3. 在项目根目录新建 `demo_lesson2.py`：
   ```python
   import os
   import sys
   from pathlib import Path

   from mini_pi.agent import run_agent
   from mini_pi.llm import OpenAICompatibleLLM
   from mini_pi.tools_shell import build_system_prompt, create_shell_tool

   workspace = Path("./playground").resolve()
   llm = OpenAICompatibleLLM(
       model=os.environ.get("MINIPI_MODEL", "gpt-4o-mini"),
       api_key=os.environ["OPENAI_API_KEY"],
       base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
   )
   shell_tool = create_shell_tool(workspace)
   system = build_system_prompt(workspace, shell_only=True)

   def on_event(event: dict) -> None:
       if event["kind"] == "tool.start":
           print(f"[工具开始] {event['name']} 参数={event['arguments']}", file=sys.stderr)
       elif event["kind"] == "tool.end":
           print(f"[工具结束] {event['name']} ({'失败' if event['error'] else '成功'}, {event['ms']}ms)", file=sys.stderr)

   prompt = " ".join(sys.argv[1:]) or "运行测试，找出为什么失败，修复 math_demo.py 后重跑测试确认通过"
   result = run_agent(llm=llm, prompt=prompt, tools={"shell": shell_tool}, system=system, on_event=on_event)
   print("\n--- 最终回答 ---\n" + result["text"])
   ```

这里顺带解释启动脚本里的 3 处小细节：
- **`Path("./playground").resolve()`**：把相对路径转成完整的绝对路径（例如 `D:\my-agent-py\playground`），这样写进系统提示词和传给子进程时都很明确。
- **`file=sys.stderr`**：把 `[工具开始]` / `[工具结束]` 这种运行过程日志打印到标准错误流（`stderr`），把模型的最终回答打印到标准输出流（`stdout`）。这样做的好处是以后把脚本输出重定向保存到文件时，过程日志不会混进最终回答里。
- **`" ".join(sys.argv[1:]) or "运行测试..."`**：`sys.argv[1:]` 是你在命令行里跟在文件名后面的参数；如果不传参数，列表为空，`" ".join(...)` 得到空字符串，`or` 就会自动启用后面的默认任务。

<details>
<summary>已配置模型服务时，运行练习脚本</summary>

在第 01 课配置好环境变量的 PowerShell 终端中执行。

```powershell
python demo_lesson2.py
```

</details>

模型可能提出不同的调用顺序。可以对照「工具开始」「工具结束」日志检查调用，再打开 `playground/math_demo.py` 查看改动，并独立运行测试核实结果。

---

下一课：[第 03 课：SSE 流式输出与失败重试](./03-streaming-and-retry.md)
