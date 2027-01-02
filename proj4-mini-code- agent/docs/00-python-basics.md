# 第 00 课：本课程用到的 Python 语法与标准库速查

**离线演示**　打开 [00_imports.py](../examples/00_imports.py)，点击「运行 Python 文件」。对照工作目录、模块名和包名。无论从哪个目录启动，程序导入的模块都是 `mini_pi.cli`。

本课是按需查阅的手册。写到后面某一课遇到不熟悉的 Python 写法时，回来查对应小节即可。

本项目只使用 **Python 3.10+ 内置标准库**，不需要 `pip install` 任何第三方包。

---

## 包和入口文件

打开项目根目录的 [main.py](../main.py)，可以看到 `from mini_pi.cli import main`。Python 会从入口文件所在的目录找到 `mini_pi/`，把里面的 `cli.py` 作为 `mini_pi.cli` 导入。这时 `from .agent import run_agent` 里的点就代表当前包 `mini_pi`。

直接点击 `mini_pi/cli.py` 的运行按钮，Python 会把它当成独立脚本，无法判断这个点指向哪个包。遇到 `attempted relative import with no known parent package`，改用 [main.py](../main.py) 或[本课示例](../examples/00_imports.py)即可。

各课示例放在 `examples/` 里，和 `mini_pi/` 并排。[辅助文件](../examples/_project.py)根据自身位置找到项目目录，加入当前 Python 进程的模块搜索路径。这样从整个仓库打开示例也能找到包，无需修改系统设置。

## 1. 类型提示（Type Hints）

我们在函数参数和返回值上写了类型提示，纯粹是为了让人一眼看懂数据结构，Python 运行时不会强制拦截：

```python
from __future__ import annotations  # 允许使用 list[str]、str | None 等简洁写法
from typing import Any, Callable

def greet(name: str, times: int = 1) -> str:
    return (f"你好，{name}\n") * times

# Callable[[str], None] 表示“接收一个 str 参数、无返回值的回调函数”
def stream(on_text: Callable[[str], None] | None = None) -> None:
    if on_text:
        on_text("一段文字")
```

## 2. 字典（`dict`）与列表（`list`）的常用写法

本项目直接用 Python 字典表示发给大模型的消息：

```python
msg = {"role": "user", "content": "你好"}

# 安全读取键：不存在时返回默认值，不抛 KeyError
role = msg.get("role", "unknown")

# 字典解包合并：复制一份并修改其中某个字段（不改原字典）
folded = {**msg, "content": "已折叠"}

# 列表解包拼接：在 messages 前面插入一条 system 消息
all_messages = [{"role": "system", "content": "你是助手"}, *messages]

# setdefault：键不存在时先放入默认值，再返回该值（第 03 课拼 SSE 分片会用到）
buffers: dict[int, dict[str, str]] = {}
current = buffers.setdefault(0, {"id": "", "name": "", "arguments": ""})
```

## 3. `dataclass`（轻量数据类）

第 02 课用 `@dataclass` 定义 `Tool`，省去手写 `__init__`：

```python
from dataclasses import dataclass

@dataclass
class Tool:
    name: str
    description: str
```

## 4. `pathlib.Path`（跨平台路径处理）

相比老旧的 `os.path.join`，`Path` 用 `/` 拼接路径，在 Windows 和 Linux/macOS 上都能自动适配：

```python
from pathlib import Path

root = Path("./playground").resolve()
target = root / "math_demo.py"
text = target.read_text(encoding="utf-8")
target.parent.mkdir(parents=True, exist_ok=True)
```

## 5. `json` 与 `urllib.request`（零依赖调用大模型 API）

```python
import json
import urllib.request

payload = {"model": "YOUR_MODEL", "messages": [{"role": "user", "content": "你好"}]}
req = urllib.request.Request(
    "https://api.openai.com/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": "Bearer sk-xxx"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    data = json.loads(resp.read().decode("utf-8"))
```

- `json.dumps(..., ensure_ascii=False)`：保存中文日志或打印时保留可读汉字，而不是 `\u4f60\u597d`。
- `with urllib.request.urlopen(...) as resp:`：`with` 语句会在离开代码块时自动关闭网络连接；如果服务端返回的是 SSE 流，可以直接 `for raw_line in resp:` 逐行读取。

## 6. `subprocess.run` 与 `subprocess.Popen`

- 第 02 课的 `shell` 工具使用 `subprocess.run(...)`：执行一条命令、等它跑完、拿到 `returncode` 和合并后的输出。
- 第 09 课的 MCP 客户端使用 `subprocess.Popen(...)`：启动一个常驻子进程，通过 `stdin` / `stdout` 持续来回收发 JSON-RPC 消息。

## 7. `unittest` 内置测试与 `mock.patch`

在 VS Code 的[测试视图](README.md#在编辑器里运行测试)中，展开 `tests`，点击文件名旁的三角可运行该文件中的用例。要运行全部用例，点击测试视图顶部的“运行所有测试”。

第 03 课会用到 `unittest.mock.patch("urllib.request.urlopen", ...)`，用来在不连真网的情况下模拟服务端返回 SSE 流或 503 错误。

---

下一课：[第 01 课：调用大模型 API 与第一次工具调用](./01-llm-and-tool-call.md)
