# 第 1 章　用现成记录打分

[课程目录](../README.md) · [函数索引](../函数索引.md) · [下一章](02-data.md)

本章围绕一件小事展开。给周航发邮件，模型把查到的邮箱也写进了答复，评分程序却少给了一分。打开[逐题记录](../验证记录.md)，对照 `sent` 这一行，就能开始练习。

## 1.1 在编辑器里核对一封邮件

1. 在 VS Code 里选择“文件 → 打开文件夹”，选中 **`proj3-LoRA-Lab`**。左侧资源管理器里应该能直接看到 `data`、`records`、`src` 和 `tests`。
2. 展开 `records`，双击 [sft.jsonl](../records/sft.jsonl#L7)。每行都是一条独立的 JSON 记录。点“查看 → 自动换行”，按 `Ctrl+F` 查找“周航”。
3. 在这条记录里找 `"turns"`，从这里往右读。模型在查联系人、请求发信之后写了“邮件已发送。” 打开 [dpo.jsonl](../records/dpo.jsonl#L7) 同一行，答复里多了 `guest0@example.org`。可把第二个文件的标签拖到编辑区右侧并排阅读。

`gold` 里存着题目、预设回执和参考句。对照查询回执可以确认地址正确，参考句却只收录了简短答复。评分程序把多写邮箱的答复记为 `review_text`，留给人判断。

只想看懂这道题，读到这里就能进入[第 2 章](02-data.md)。下面的操作用于亲自重算成绩。

## 1.2 用按钮运行离线练习

这些步骤以 Windows、Python 3.12 和 VS Code 为例。重算成绩无需模型权重和显卡。首次安装扩展和依赖时需要联网，已有本地安装包也可离线准备。

1. 点击左侧“扩展”，安装 Microsoft 的 **Python** 和 **Python Debugger**。打开“查看 → 命令面板”，搜索 `Python: Create Environment`，选择 `Venv` 和本机 Python 3.12。如果依赖列表中有 [requirements-offline.txt](../requirements-offline.txt)，只勾选这一份。完整的 `requirements.txt` 留给训练实验。已有 `.venv` 可直接进入下一步。
2. 在命令面板运行 `Python: Select Interpreter`，选择当前项目 `.venv` 下的解释器。已通过清单安装依赖就直接进入第 3 步。

<details>
<summary>没有看到离线依赖清单时，展开手动安装方法</summary>

打开“终端 → 新建终端”，选择 PowerShell，粘贴下面这一行并回车。

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
```

</details>

3. 点击左侧“运行和调试”，在顶部下拉框里选择一项，点击旁边的绿色三角。结果显示在下方终端。

| 配置 | 看哪里 |
| --- | --- |
| 检查数据 | 训练集有 32 条示范对话、16 对偏好样本，测试集有 10 道题 |
| 全部测试 | `Ran 10 tests` 和 `OK` 表示随附代码的十项测试通过 |
| 重算十题 | 三次 `whole` 分别是 `1 / 10`、`3 / 10`、`2 / 10`。往下能找到 `sent wrong_step ok review_text` |

如果下拉框没有上述选项，检查“文件 → 打开文件夹”选中的是否是 `proj3-LoRA-Lab` 本身，左侧能否找到 `.vscode/launch.json`。遇到 `No module named jsonschema`，请核对状态栏选中的解释器和依赖安装目录是否指向同一个 `.venv`。

“重算十题”读取原始 `turns` 后重新评分。改动评分规则后，无需重新生成模型回答。十项代码测试用于验证程序行为，十道评测题用于观察模型行为。

<a id="shell"></a>

## 1.3 使用命令运行或继续训练

后面各章里的 PowerShell 示例都在本项目目录运行。需要运行命令时，在“终端 → 新建终端”中打开 PowerShell，展开下面的设置。做图形界面练习可以跳过本节。

<details>
<summary>建立环境、恢复终端变量和重算成绩</summary>

还没有 `.venv` 时，用 `python -m venv .venv` 创建环境。每次新开终端都要恢复下面的变量。接着做同一组实验时，模型和结果目录要和上次相同。

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = "1"
$py = ".\.venv\Scripts\python.exe"
$model = "Qwen/Qwen3-0.6B"
$run = "runs/demo"
```

`& $py` 让 PowerShell 用本项目的解释器运行脚本。下面三行依次安装评分依赖、运行代码测试、重算模型成绩。已装过依赖可跳过第一行。

```powershell
& $py -m pip install jsonschema==4.25.1
& $py -m unittest discover -s tests -v
& $py src/evaluate.py compare --out records
```

macOS 或 Linux 下可用 `python3 -m venv .venv` 创建环境，设置 `py=".venv/bin/python"`、`model="Qwen/Qwen3-0.6B"`、`run="runs/demo"`。Python 命令的 `& $py` 换成 `"$py"`，PowerShell 的多行输入可改为 `cat <<'EOF' | "$py" -`，脚本末尾单独一行写 `EOF`。

</details>

## 1.4 准备训练环境

想运行第 4 章的 `inspect`，需要安装训练依赖并下载分词器，CPU 即可。生成回答和训练适配器还要求单张支持原生 BF16 的 CUDA 显卡。第 6 章的合并操作在 CPU 上进行。

<details>
<summary>安装完整依赖，检查显卡和下载设置</summary>

在已设置 `$py` 的终端里执行。下面使用[参考实验](../验证记录.md)的 CUDA 12.8 组合，其他环境请按驱动和 PyTorch 支持的版本选择安装源。

```powershell
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -c "import torch; print(torch.__version__); print(torch.cuda.is_available(), torch.cuda.is_bf16_supported(including_emulation=False))"
```

最后一行显示两个 `True` 时，环境通过了脚本的 CUDA 和 BF16 检查。出现 `False` 时可以继续做离线练习。检查显卡和驱动时可打开 Windows 任务管理器的“性能 → GPU”，再对照打印出的 PyTorch 版本，检查是否误装 CPU 版。

模型可通过 `$model` 指向本地权重目录。使用 Hugging Face 镜像时，可在当前终端设置 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。镜像由第三方提供。

</details>

自己的实验结果放入 `runs/demo` 等独立目录。`records/` 保留作对照，仅在重算随附成绩时传给 `compare`。

[下一章 · 检查工具定义和数据](02-data.md) · [离线回放](03-baseline.md#replay)
