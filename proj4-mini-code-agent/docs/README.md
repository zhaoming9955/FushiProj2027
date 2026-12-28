# Proj 4 · Mini Pi Py 学习路线

[项目首页](../README.md) · [离线演示](../README.md#第一次离线运行) · [六次工具调用](../README.md#复现六次工具调用) · [毕业练习](07-cli-and-capstone.md#capstone)

第 1 轮，模型提出 `read`。第 2 轮，文件内容已经在对话里了。接下来七课，你会亲手写出中间那段程序，让它既能把文件读回来，也能把一次失败的测试送回模型。

## 准备两个目录

- **运行现成项目**时，在 `proj4-mini-code-agent/` 里打开终端。这里能同时看到 `mini_pi/`、`tests/` 和 `exercises/`。
- **跟着讲义写代码**时，另建一个空文件夹。第 01 课写一个脚本，从第 02 课开始逐步搭建自己的 `mini_pi/`。文中的“新建”和“替换”都指练习副本。

还没有可用的模型服务，可以做第 01 课开头的离线观察，再用第 02 课的脚本模型练习循环。第 07 课的修复测试也能离线运行。让模型自行选择工具时，再按[连接说明](../README.md#接入模型服务)配置服务。

## 七课主线

| 课次 | 这次写什么 | 完成后检查 |
| --- | --- | --- |
| [01 第一次工具调用](01-llm-and-tool-call.md) | 用 `lesson1_tool_call.py` 发出请求，把本地结果交回模型 | 请求 ID 和回执的 `tool_call_id` 能配对 |
| [02 让调用循环起来](02-shell-loop-agent.md) | 写 `run_agent`，接入 `shell` | 模型能收到工具结果，连续调用也有轮数上限 |
| [03 处理流式响应](03-streaming-and-retry.md) | 拼接分段到达的参数，处理网络中断 | 已经输出过的内容不会因重试再打印一遍 |
| [04 读写和修改文件](04-minimal-file-tools.md) | 给助手加上 `read`、`write`、`edit` | 待替换的文字出现两次时，工具拒绝改动 |
| [05 保存会话](05-session-and-context.md) | 分批写入 JSONL，统计上下文用量 | 重开会话后，调用和结果仍能配对 |
| [06 压缩长对话](06-context-compaction.md) | 折叠较早的长输出，为旧消息生成摘要 | 最近的工具结果仍然完整，能核对摘要是否保留关键约束 |
| [07 组装命令行程序](07-cli-and-capstone.md) | 接好 `cli.py`，在同一次会话里修改网址生成规则 | 新版合并连续空白，旧版仍保留下划线 |

遇到类型标注、回调或文件操作时，查阅[第 00 课 · Python 语法与标准库](00-python-basics.md)。讲义里的“动手实现”适合自己写一遍，“直接复制”部分可以用给出的代码运行，回头再读。

## 在编辑器里运行测试

**运行完整项目。** 在 VS Code 的「运行和调试」中，选择[读取 README、修复练习或全部测试](../README.md#第一次离线运行)。全部测试包含 18 项，其中 1 项会在临时文件夹里完成整次修复。

**只跑一课。** 下面的步骤也适用于你自己编写的练习副本。

1. 用「文件 → 打开文件夹」打开包含 `mini_pi/` 和 `tests/` 的目录。装好 Microsoft 的 Python 扩展后，打开任意一个 `.py` 文件。
2. 点击左侧烧杯图标「测试」，选择「配置 Python 测试」，依次选 `unittest`、`tests` 目录和匹配 `test_*.py` 的文件模式。已有配置时直接展开测试列表。
3. 找到当前课的测试文件，点击旁边的运行按钮。绿色对勾表示通过，点开失败项可以跳到对应断言。新建的文件没出现时，保存文件并点击测试视图顶部的刷新按钮。

第 02 课的 `test_agent.py` 包含两项测试，分别检查工具结果回传和轮数上限。第 07 课的 `test_e2e.py` 把六次工具调用放进一个场景，场景中的两项新旧接口测试由子进程执行。

<details>
<summary>命令行替代方法</summary>

在包含 `tests/` 的目录下运行，文件名可替换成对应课的测试文件名。

```powershell
python -m unittest discover -s tests -p "test_agent.py" -v
```

</details>

[VS Code 官方测试指南](https://code.visualstudio.com/docs/python/testing) · [Python 调试指南](https://code.visualstudio.com/docs/python/debugging)

## 两课拓展

- [08 Skills](08-extension-skills.md)　给模型一份技能目录，等任务用到某项技能时，再读取它的完整说明。
- [09 MCP](09-extension-mcp.md)　通过标准输入输出连接本地工具服务，把外部工具接入已有循环。
