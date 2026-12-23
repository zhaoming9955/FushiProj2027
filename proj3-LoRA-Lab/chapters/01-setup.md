# 第 1 章　装好环境，先用现成记录跑一次评分

[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](02-data.md)

还没下载模型也能先动手。本章会搭好虚拟环境，用随附的实验记录重算十道题，找出那道“分数下降，回答却没错”的题，后面再回过头看它的原始输出。

## 1.1 在项目根目录打开 PowerShell

从仓库根目录运行 `cd proj3-LoRA-Lab`。如果刚做完 [README 里的评分练习](../README.md#先用现成记录打分)，你已经在这个目录里，保留现有的 `.venv` 即可。以下命令使用 Windows PowerShell 和 Python 3.12。

```powershell
Get-Location
Get-ChildItem -Name
python --version
Test-Path .\src\train.py
```

最后一条应打印 `True`，目录里还应有 `data/` 和 `records/`。Windows PowerShell 读取中文文件时，请像后文一样显式指定 UTF-8。

## 1.2 建立独立环境

首次运行先创建虚拟环境。已有 `.venv` 就跳过第一行，继续设置终端变量。

```powershell
python -m venv .venv
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = "1"
$py = ".\.venv\Scripts\python.exe"
$model = "Qwen/Qwen3-0.6B"
$run = "runs/demo"
```

接下来按你的硬件条件二选一安装依赖：

- **仅做离线练习（无 GPU，学习第 1、2、3.4、8、9 章）**：只需安装 `jsonschema`，无需下载 PyTorch 和大模型生态包：

```powershell
& $py -m pip install jsonschema==4.25.1
```

- **完整 GPU 实验（含训练与推理）**：先按 CUDA 版本单独安装 PyTorch，再装 [requirements.txt](../requirements.txt) 中的配套依赖并检查冲突：

```powershell
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
```

命令里的 `&` 让 PowerShell 执行变量保存的程序路径，每次都用 `& $py` 就不会污染系统 Python。前两行编码设置能保证后面通过管道传给 Python 的中文代码不乱码。如果国内访问 HuggingFace 较慢，可以在同一终端补一行镜像环境变量，再执行后续下载分词器或权重的命令：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

若 `pip check` 报冲突或运行报 `No module named ...`，先用 `& $py -c "import sys; print(sys.executable)"` 核对当前 Python 是否指向本项目里的 `.venv`。

> **macOS / Linux 用户**：创建环境用 `python3 -m venv .venv`，把 `$py` 换成 `.venv/bin/python` 即可；如果本机 CUDA 驱动低于 12.8，请按 PyTorch 官网对应 CUDA 版本的安装地址调整 `--index-url`。

## 1.3 验证代码，并重算一次真实评分

```powershell
& $py -m unittest discover -s tests -v
& $py src/evaluate.py compare --out records
```

第一条只运行单元测试，随附代码应报告 `Ran 10 tests` 和 `OK`。第二条读取 `records/` 里的已有输出，按 `base → sft → dpo` 顺序重新算分，全程不加载模型，也不依赖 PyTorch。终端里重点看这几行：

```text
whole 1 / 10
whole 3 / 10
whole 2 / 10
...
sent wrong_step ok review_text
```

前三行分别来自三个阶段的汇总，最后一行展示了 `sent` 这道题在三阶段的判定变化。第三个阶段标成 `review_text`，说明它没逐字命中参考句，需要人工读原文确认。现在就能把两条回答并排打印出来：

```powershell
foreach ($stage in "sft","dpo") {
    $rows = Get-Content "records/$stage.jsonl" -Encoding UTF8 | ConvertFrom-Json
    $item = $rows | Where-Object { $_.id -eq "sent" }
    "$stage  $($item.turns[-1].text)"
}
```

两条都报告了发信成功，后一条还把查到的邮箱顺手写了出来，第 8 章会用回执核对它。由于 `compare` 总是读取原始 `turns` 重算，而不是沿用记录里保存的旧 `score`，之后修改评分规则时不必重新跑模型生成。

## 1.4 确认显卡是否支持原生 BF16

如果安装了完整依赖并准备跑 GPU 训练，执行下面这行检查：

```powershell
& $py -c "import torch; print(torch.__version__); print(torch.cuda.is_available(), torch.cuda.is_bf16_supported(including_emulation=False))"
```

两个布尔值都为 `True` 时即可推进第 3、5、6、7 章的 GPU 实验；只要有一个是 `False`，先完成离线的数据检查、回放、评分与单测章节。用 `nvidia-smi` 可以确认驱动是否正常识别了显卡；如果系统能看到显卡而 PyTorch 返回 `False`，通常是误装了 CPU 版 PyTorch。

`records/` 存放随附输出，`runs/demo` 留给自己的实验。接下来做[第 2 章的数据检查](02-data.md)。只装了 `jsonschema` 的同学，检查完直接跳到[第 3.4 节回放](03-baseline.md#replay)。

---

[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](02-data.md)
