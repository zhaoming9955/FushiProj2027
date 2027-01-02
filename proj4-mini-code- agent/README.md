# Proj 4 · 用 Python 写一个编程助手（Mini Pi Py）

标题里多打了两个空格，生成的网址就多出两个连字符。这次你会写一个编程助手，让它读规范、补测试、改代码，还要保证旧网址的生成规则照常工作。

[课程首页](../README.md) · [上一个项目 · Qwen3 工具调用](../proj3-LoRA-Lab/README.md) · [第一次离线运行](#第一次离线运行) · [毕业练习](#复现六次工具调用) · [逐课讲义](docs/README.md)

这是第 3 个简历项目，安排在 Day 29–37，共 34 小时。用 **Python 3.10 及以上版本**，只依赖标准库。[逐课演示](docs/README.md#逐课离线演示)都可以离线运行，无需显卡、模型权重或 API 密钥。

## 从一次工具调用到多轮协作

Proj 3 里，模型写出一条 Bash 命令，评测程序用两份文件验证输出，给出成绩后这道题就结束了。这里把执行结果写回会话。`read` 读到的文件内容、`shell` 跑出的测试报错，都能帮助模型决定下一步。这个项目可以独立运行，无需下载 Proj 3 的模型。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/09-model-4.svg#still">
  <img width="100%" src="../assets/progression/09-model-4.svg" alt="编程助手在模型和工具之间传递消息。读规范和源码，补测试，看到失败后改代码并复测。每次调用及其结果一起写入会话。">
</picture>

蓝色表示请求，棕色表示结果。模型提出调用，`Agent` 负责找到工具、执行它，再把请求和结果一起写入会话。下一轮，模型就能看到上一步发生了什么。如果回复里没有新的工具调用，循环结束。默认最多进行 12 轮主对话。一轮回复可以提出多次调用，程序会逐个执行。

<a id="calculation"></a>

### 让工具结果成为下一轮的输入

读取大文件后，会话可能塞不下全部历史。[压缩程序](mini_pi/session.py)会把较早的消息整理成摘要。图中复现[会话测试](tests/test_session.py)里保留最近一个批次的例子。旧消息变成摘要，编号 `c1` 的读取请求和结果一起保留。上下两行是压缩前后的可见消息，磁盘上的原始记录仍在。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/18-context.svg#still">
  <img width="100%" src="../assets/progression/18-context.svg" alt="旧历史缩成摘要，调用和结果的 ID 都是 c1，两条消息一起保留。可见消息的估算词元数由 1306 降至 132。">
</picture>

程序把可见消息序列化为 JSON，按 UTF-8 字节数除以 3 向上取整。这组测试从 3,917 字节变成 394 字节，估算量从 1,306 降到 132 个词元。实际分词结果取决于模型。

[对照本节讲义](docs/06-context-compaction.md) · [回到五个实验](../README.md#跟着动图做五个实验)

## 第一次离线运行

1. 在 VS Code 中打开整个课程仓库，确认已安装 Microsoft 的 **Python** 扩展。
2. 展开 `proj4-mini-code- agent`，打开 [main.py](main.py)。点击底部的 Python 版本，选择[仓库根目录的共享环境](../README.md#五个项目共用一个环境)。只做本项目的离线演示时，也可以直接选择已有的 Python 3.10 或更高版本。
3. 点击编辑器右上角的「运行 Python 文件」，在下方终端对照两轮消息。

[第 00 到 09 课的示例](docs/README.md#逐课离线演示)也用同一个按钮运行。打开 `examples/` 中对应编号的文件即可，各课互相独立。`mini_pi/` 里的文件供程序导入，直接运行 `cli.py` 或 `agent.py` 会丢失[包名信息](docs/00-python-basics.md#包和入口文件)。

| 发送给模型之前 | 消息 | 观察重点 |
| --- | --- | --- |
| 第 1 轮 | 1 条 | `user` 给出读取请求 |
| 第 2 轮 | 3 条 | 新增 `assistant` 的调用和 `tool` 的读取结果，两者的 ID 相同 |

最后的答复会带上文件开头的 `# Proj 4`。试着在练习副本里改一下标题，再跑一次。即使换掉提示词，默认工具齐全时，[演示模型](mini_pi/llm.py)也会固定选择 `read` 读取 `README.md`。这项演示关闭了会话保存，退出后不会留下对话文件。

## 复现六次工具调用

> 把标题里的连续空格合成一个连字符。旧版生成的网址仍要保留下划线。

两个函数分别服务于新旧网址。在 `Hello` 和 `World` 之间，新版 `slugify` 的测试放了**三个空格**，旧版 `legacy_slug` 的测试放了**一个空格**。打开 [07_capstone.py](examples/07_capstone.py)，点击「运行 Python 文件」。

<picture>
  <source media="(max-width: 720px)" srcset="../assets/progression/10-result-4-mobile.svg">
  <img width="100%" src="../assets/progression/10-result-4.svg" alt="新入口 slugify 的输出从 hello---world 修复为 hello-world，旧入口 legacy_slug 仍然输出 hello_world。">
</picture>

**第 4 步出现 `FAILED` 是预期结果。** 继续看第 6 步，终端应显示 `Ran 2 tests` 和 `OK`。示例按预设顺序提出请求，程序在[起始练习](exercises/slugify/)的临时副本里实际读写文件、运行测试。退出时临时副本自动清理。

| 调用 | 工具 | 可核对的结果 |
| --- | --- | --- |
| 1、2 | `read` | 读规范和代码，找到逐个替换空格的旧写法 |
| 3 | `write` | 写入 `test_slugify.py`，用三个空格复现问题 |
| 4 | `shell` | 只跑新测试，退出码为 `1`。实际得到 `hello---world` |
| 5 | `edit` | 在 `slugify` 中把一段连续空白替换为一个连字符 |
| 6 | `shell` | 同时跑新旧两项测试，退出码为 `0`，两项都通过 |

### 用断点观察会话和测试

想查看循环内部的变量，可以运行[端到端测试](tests/test_e2e.py)。在 VS Code 中打开整个课程仓库，安装 Microsoft 的 **Python Debugger** 扩展。点击左侧「运行和调试」，从[三项配置](../.vscode/launch.json)中选择 **修复练习**，点击绿色三角。它把六次调用和会话压缩合在一项测试里，因此外层结果是 `Ran 1 test` 和 `OK`。其余两项是 **读取 README** 和 **全部测试**。

**查看两次测试的输出。** 打开 [tests/test_e2e.py](tests/test_e2e.py)，用「编辑 → 查找」定位 `if step == 4:` 和 `if step == 6:` 下方的两行 `assert last["content"]`，点击两条断言行号左边的空白处，出现红点就设好了断点。再次启动 **修复练习**，程序暂停时在左侧「变量」里展开 `last`，查看 `content`。点击「继续」，比较两次的退出码。再点一次「继续」让测试跑完。点红点可移除断点。

测试也会压缩历史消息。查找 `saw_summary`，能看到脚本怎样确认摘要里仍有“保留旧入口”的要求。这里的摘要由脚本提供，换用真实模型时还需要核对它写出的内容。

**自己试一次。** 把[起始文件夹](exercises/slugify/)复制到单独的练习目录，按[第 07 课](docs/07-cli-and-capstone.md#capstone)再补一个含制表符的例子。上面的离线测试只覆盖连续空格，制表符留给你验证。

## 按开发顺序学习

| 学习任务 | 讲义 | 对照源码 |
| --- | --- | --- |
| 把一次调用和结果配对，再让模型连续调用工具 | [01 第一次调用](docs/01-llm-and-tool-call.md) · [02 循环](docs/02-shell-loop-agent.md) | [agent.py](mini_pi/agent.py) · [tools_shell.py](mini_pi/tools_shell.py) |
| 拼回分段到达的回复，给助手加上读、写、改三个工具 | [03 流式响应](docs/03-streaming-and-retry.md) · [04 文件工具](docs/04-minimal-file-tools.md) | [llm.py](mini_pi/llm.py) · [tools_files.py](mini_pi/tools_files.py) |
| 关闭终端后继续会话，压缩旧消息时保留调用和结果 | [05 保存会话](docs/05-session-and-context.md) · [06 压缩](docs/06-context-compaction.md) | [session.py](mini_pi/session.py) |
| 组装命令行程序，在同一会话里完成网址改造 | [07 毕业实战](docs/07-cli-and-capstone.md) | [cli.py](mini_pi/cli.py) · [端到端测试](tests/test_e2e.py) |
| 按需读取技能说明，接入外部工具 | [08 Skills](docs/08-extension-skills.md) · [09 MCP](docs/09-extension-mcp.md) | [skills.py](mini_pi/extensions/skills.py) · [mcp.py](mini_pi/extensions/mcp.py) |

刚开始学 Python，遇到类型标注、回调或文件操作时，可以翻[第 00 课](docs/00-python-basics.md)。在「运行和调试」里选择 **全部测试**，成品项目应通过 18 项测试，包含上面的修复练习。要单独运行某一课的测试，可用[测试视图](docs/README.md#在编辑器里运行测试)。

测试套件中的修复、Shell 和 MCP 测试还会启动名为 `python` 的子进程。如果它提示找不到命令，请检查 Python 安装程序中的“加入 PATH”选项，重新打开 VS Code 后再试。逐课演示直接使用编辑器选中的 Python。

<details>
<summary>不用 VS Code 时，在终端运行同样的三项练习</summary>

在文件管理器中打开项目文件夹，右键空白处选择「在终端中打开」。下面三行依次对应读取 README、修复练习和全部测试，可按需运行其中一行。

```powershell
python main.py
python -m unittest discover -s tests -p "test_e2e.py" -v
python -m unittest discover -s tests -v
```

</details>

## 接入模型服务

想让模型自行选择工具，需要支持工具调用和流式回复的 Chat Completions 兼容服务。客户端会在基础地址后追加 `/chat/completions`。以下配置只用于接入服务，离线练习可以跳过。

`shell` 会以当前用户的权限执行命令，文件内容可能随对话发送给模型服务。请使用不含密钥和私人文件的练习副本。`--cwd` 指定命令开始执行的目录，无法隔离权限。

<details>
<summary>在 VS Code 中连接服务、启动交互模式并恢复会话</summary>

在项目文件夹中选择「终端 → 新建终端」，使用 PowerShell。将三个占位值换成自己的设置，密钥请勿写入仓库。

```powershell
$env:OPENAI_BASE_URL = "https://你的服务地址/v1"
$env:OPENAI_API_KEY = "你的密钥"
$env:MINIPI_MODEL = "你的模型名"
python -m mini_pi.cli --debug-messages
```

启动后输入“帮我看看 README.md”，然后输入 `/context` 查看本次会话。默认日志在工作目录下的 `.mini-pi-py/sessions/`。重新打开 PowerShell 时要重新配置环境变量，从同一目录运行 `python -m mini_pi.cli --continue` 可以继续最近一次会话。

</details>
