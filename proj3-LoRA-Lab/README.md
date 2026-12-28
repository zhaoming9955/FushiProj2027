# Proj 3 · 用 LoRA 微调 Qwen3-1.7B，让它调用 Bash

同样一份气象日志，读开头用 `head`，读末尾用 `tail`。只差一个词，命令就可能取错数据。这个项目用 500 道题检查模型写出的命令，**微调前通过 69 题，微调后通过 242 题**。

[课程首页](../README.md) · [上一个项目 · miniGPT](../proj2-minigpt/) · [读懂一条调用](#读懂一条调用) · [教学文档](#教学文档) · [在编辑器里复现](#在编辑器里复现)

## 读懂一条调用

> weather_02.log 保存了气象站的采样记录。只显示开头的 2 行，空行也占一行。

在 Proj 2，模型直接回答故事中的问题。这里模型看不到文件内容。它写下工具名 `bash` 和参数 `command`，评测程序检查格式，再把命令交给隔离环境执行。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/07-model-3.svg#still">
  <img width="100%" src="../assets/progression/07-model-3.svg" alt="模型生成 head -n 2 weather_02.log。A、B 两份日志内容不同，取出的前两行分别与预期相符。">
</picture>

这是微调后模型在 `read-005` 上的完整 `reply`。图中只画了 `command` 里的命令。

```text
<tool_call>{"name":"bash","arguments":{"command":"head -n 2 weather_02.log"}}</tool_call>
```

**没有显卡也能核对这道题。** 在 VS Code 中打开 [基座报告](results/lora_sft_v1/base_full.json) 和 [微调报告](results/lora_sft_v1/lora_full.json)，用「编辑 → 查找」搜索 `read-005`。展开同一题的 `runs`，里面有两次执行记录。

| 观察位置 | 原始 Qwen3 | 合并 LoRA 后 |
| --- | --- | --- |
| `parsed.arguments.command` | `tail` 取末尾，还给 `-s` 传了无效的时间参数 | `head -n 2` 取开头两行 |
| `runs` | 两次退出码都为 1，错误信息在 `stderr` | 两次退出码都为 0，各自的 `stdout` 都和 `expected` 相同 |
| `reason` | `execution_error` | `ok` |

两份文件同名，内容不同。第一份的首行以 `005-0-00` 开头，第二份以 `005-1-00` 开头。把第一份的答案抄到第二份就会丢分。[题目和两份原始日志](data/benchmark/reading.jsonl)都在第 5 行。

## 实验结果摘要

<picture>
  <source media="(max-width: 720px)" srcset="../assets/progression/08-result-3-mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/08-result-3.svg#still">
  <img width="100%" src="../assets/progression/08-result-3.svg" alt="同一批 500 题，基座有 409 条有效调用，69 题通过。LoRA 有 499 条有效调用，242 题通过。">
</picture>

| 评测内容 | 基座 | 合并 LoRA 后 | 逐题报告 |
| --- | ---: | ---: | --- |
| 快速检查，25 题 | 13 / 25（52.0%） | 23 / 25（92.0%） | [基座](results/lora_sft_v1/base_smoke.json) · [微调](results/lora_sft_v1/lora_smoke.json) |
| 正式评测，有效调用 | 409 / 500（81.8%） | 499 / 500（99.8%） | [基座](results/lora_sft_v1/base_full.json) · [微调](results/lora_sft_v1/lora_full.json) |
| 正式评测，整题通过 | 69 / 500（13.8%） | 242 / 500（48.4%） | [按题号配对](docs/04_results.md#paired) |

**有效调用只说明程序能接收这条命令。** 在微调报告里查找 `field-007`。题目要求把前两行的站点代码转成小写。模型漏掉了提取第二列的操作，第一行输出了 `hub00,hub,14,rush`，标准答案只有 `hub`。命令正常退出，评测仍会记为 `wrong_output`。

这次用 2,801 条训练样本做监督微调（SFT），另留 203 条验证。LoRA 给 28 个 Transformer 块中的 196 个线性层各加一对小矩阵，只更新约 1% 的参数。秩为 16，缩放系数为 32 / 16 = 2。在 RTX 3090 上训练两轮共 352 步，用时约 12.28 分钟，[验证损失](results/lora_sft_v1/train_log.json)从 2.4455 降到 0.4644。

两组评测都关闭思考与随机采样，每批 24 题，最多生成 256 个词元。正式评测的平均生成耗时从每题 0.212 秒降到 0.072 秒，吞吐量从 253.9 增至 425.5 词元/秒。这个时间按批次分摊，未计入沙箱执行。[输出长度与耗时分析](docs/04_results.md)

<a id="calculation"></a>

### 从全参数微调到低秩更新

Proj 2 的监督微调更新全部参数。这里冻结原权重，给投影层加一条可训练的旁路。图中把秩缩到 1，输入取 `[u, v, 0]`。小矩阵 A 把它压成一个数 `u − v`，矩阵 B 决定增量的方向。试着追踪 `[2, 0, 0]` 和 `[1, −1, 0]`，两者的差值都是 2，最后落到同一个点。直线上的是旁路增量，原模型的输出仍然保留。实际实验用的秩为 16。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/16-rank-one.svg#still">
  <img width="100%" src="../assets/progression/16-rank-one.svg" alt="把输入限制在第三维为零的平面。秩一旁路把网格投影成一条直线，方向由 B 决定。">
</picture>

[跟着矩阵乘法算出直线方向](docs/01_theory.md#lora-geometry) · [下一段 · 把执行结果写回会话](../proj4-mini-code-agent/README.md#calculation)

## 教学文档

| 讲义 | 配套练习 |
| --- | --- |
| [01 · 微调数学原理](docs/01_theory.md) | 移动标签，算三个位置的损失，再用向量相加看懂 LoRA |
| [02 · 训练数据构造](docs/02_data.md) | 打开 [训练集](data/sft/train.jsonl) 第 1 行，找出稳定排序对应的参数 |
| [03 · 评测验证方法](docs/03_evaluation.md) | 区分命令报错和输出不符 |
| [04 · 实验结果分析](docs/04_results.md) | 对照 500 个题号，找出从对变错的 16 题 |
| [05 · 训练代码函数详解](docs/05_code_train.md) | 在 `LoRALinear.forward` 中找出原输出和增量 |
| [06 · 评测代码函数详解](docs/06_code_eval.md) | 跟踪一次调用从 `parse_reply` 到 `grade` 的过程 |
| [07 · 环境安装指南](docs/07_setup.md) | 配置 Python、沙箱和本地模型 |

## 在编辑器里复现

在 VS Code 里选择「文件 → 打开文件夹」，打开 `proj3-LoRA-Lab`。安装 Python 扩展，点击底部状态栏选择解释器。下表里的脚本都可以用右上角的「运行 Python 文件」启动。模型生成的命令只交给项目沙箱执行。

| 要做的事 | 打开文件及设置 | 核对结果 |
| --- | --- | --- |
| 检查数据，无需模型 | [check_overlap.py](check_overlap.py)，只需 Python 标准库 | 训练和验证文件未命中题库保留项 |
| 验收参考命令，无需显卡 | 按[环境指南](docs/07_setup.md)配置 Linux 或 WSL 2 沙箱，运行 [verify_benchmark.py](verify_benchmark.py) | 参考命令应通过 500 / 500 题，这一步没有让模型作答 |
| 评测基座 | 把权重放在 `models/Qwen3-1.7B/`，打开 [run_experiment.py](run_experiment.py)，保留 `SUITE = "smoke"` | 打开 `outputs/classroom.json`，查看 `summary` 和 `samples` |
| 训练与合并 | [train_lora.py](train_lora.py) 文件顶部可调整训练参数 | `outputs/lora_qwen3_1_7b_adapter/` 保存适配器和日志，`outputs/lora_qwen3_1_7b/` 保存合并模型 |
| 评测微调模型 | 将 `MODEL_DIR` 改为 `ROOT / "outputs" / "lora_qwen3_1_7b"`，给 `OUT_FILE` 换一个新文件名 | 保持相同题集和生成设置，对照两份报告。正式评测时两组都改用 `SUITE = "full"`，分别保存 |
| 调试单题 | [infer.py](infer.py) 顶部可以改模型路径和问题 | 查看原始回复、生成长度和截断标志。此脚本不执行命令 |

**下一步 · [Proj 4 编程助手](../proj4-mini-code-agent/)**　这里每道题只有一次调用机会。在下一个项目里，测试失败会成为下一轮对话的输入，助手可以读报错、改代码、再跑测试。
