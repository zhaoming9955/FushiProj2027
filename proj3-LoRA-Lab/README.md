# Proj 3 · 用 Qwen3 练习 LoRA 微调与工具调用

[课程首页](../README.md) · [上一个项目 · miniGPT](../proj2-minigpt/README.md#全参数-sft-阅读问答实验) · [九章讲义](#九章实操) · [函数索引](函数索引.md) · [验证记录](验证记录.md)

Proj 2 里，问谁去了公园，miniGPT 能从故事里找到 Rose。这次用户只写了收件人的姓名和部门，模型要先查通讯录，才知道邮件该发到哪里。

> 给运营部周航发一封信。主题为“到访”，正文为“明天九点见”。

原版 Qwen3-0.6B 填了 `your_email@example.com`，直接请求发信。程序拦住了这次调用。用 LoRA 做完监督微调（SFT），模型分三轮完成了任务。蓝色箭头表示请求，橙色箭头表示回执。**工具由程序模拟，不会真的发送邮件。**

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/07-model-3.svg#still">
  <img width="100%" src="../assets/progression/07-model-3.svg" alt="Qwen3 在投影层上训练 LoRA。模型先请求查联系人，拿到邮箱后请求发信，再根据发送回执答复。">
</picture>

1. **查联系人。** 模型把“运营部周航”写成 `search_contacts` 的两个参数。程序核对姓名和部门，返回 `guest0@example.org`。
2. **请求发信。** 模型把查到的地址填进 `send_email` 的 `to_email`，主题和正文照抄用户原话。
3. **读回执。** 程序返回 `sent`，模型才回答“邮件已发送。”

这个项目安排在 Day 20–28，共 34 小时。你可以先回放上面的三轮对话，再自己训练。这里换用现成的 Qwen3，**无需 Proj 2 的权重**。

## 先用现成记录打分

从仓库根目录打开 PowerShell。下面的命令用 Python 3.12 建独立环境，只安装评分需要的依赖。已进入本项目目录就跳过第一行。如果已经有 `.venv`，也可以跳过第二行。

```powershell
cd proj3-LoRA-Lab
python -m venv .venv
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m pip install jsonschema==4.25.1
& $py -m unittest discover -s tests -v
& $py src/evaluate.py compare --out records
```

看到 `Ran 10 tests` 和 `OK`，说明十项代码测试通过。接下来打印的是模型在十道题上的成绩。程序从 [原模型](records/base.jsonl)、[SFT](records/sft.jsonl) 和 [DPO](records/dpo.jsonl) 的原始对话重新打分，全程不用显卡和模型权重。

<picture>
  <source media="(max-width: 720px)" srcset="../assets/progression/08-result-3-mobile.svg">
  <img width="100%" src="../assets/progression/08-result-3.svg" alt="十题中，原模型、SFT 后、DPO 后严格匹配 1、3、2 题，逐题人工复核后分别认可 2、5、5 题。">
</picture>

终端的 `whole` 对应图里的**严格匹配**。程序逐轮核对工具和参数，有最终答复时还要求它命中参考句。**人工复核**再对照回执，判断换了说法的答复是否也能算对。第二行数字来自[逐题记录](验证记录.md)。

找到 `sent wrong_step ok review_text` 这一行。原模型跳过了查邮箱，SFT 的答复命中参考句，直接偏好优化（DPO）后的答复则多写了邮箱。对照回执，地址正确，所以人工复核时这题仍算对。

**再看一道反例。** 跑完[周航这道题的离线回放](chapters/03-baseline.md#replay)，接着[对照两位同名的赵康](chapters/08-score.md#many)。这次 SFT 和 DPO 都选了通讯录里的第一位。正确的下一步是请用户确认收件人。

## 从全参数微调到 LoRA

在 Proj 2，你给答案词元算损失，更新整个 miniGPT。到了这里，查联系人、填发信参数、报告结果都要学。程序把这样的三轮对话拆成三个训练样本，每次只给当前这轮助手输出算损失。模型能读到回执，回执由程序提供。

| 学习重点 | 这次动手做什么 |
| --- | --- |
| LoRA 决定更新哪些参数 | 冻结原权重，在每个选中的投影层旁训练两个小矩阵。先从熟悉的 `q_proj` 和 `v_proj` 看起 |
| SFT 用正确示范训练 | 把 32 条训练对话拆成 40 个助手回复目标，保存第一份适配器，再合并到原模型 |
| DPO 用成对回答训练 | 对同一条请求，标出更合适和较差的回答。在合并模型上训练第二份适配器 |

参考实验的 SFT 和 DPO **各更新两步**，分别用到 4 个训练目标和 4 对偏好样本。十道题足够练习逐轮排错。想比较训练方法，可以按[第 7 章](chapters/07-dpo.md)的建议扩充数据，另留一批没参与调参的题。

## 九章实操

**没有显卡**，从第 1、2 章开始，接着做[第 3.4 节回放](chapters/03-baseline.md#replay)，再读第 8、9 章。最后自己写一条测试，拦住格式正确、收件人却填错的调用。

**准备训练**，按第 1 章装完整依赖，检查单卡 CUDA 和原生 BF16 支持，再顺读九章。第 4 章可以在 CPU 上运行，装好训练依赖后只需下载分词器文件。第一次用 0.6B 跑通，换 1.7B 时另建实验目录，从基线开始。仓库不含模型权重。

| 章节 | 动手结果 |
| --- | --- |
| [第 1 章　装好环境，先用现成记录跑一次评分](chapters/01-setup.md) | 核对 10 项测试和三份成绩单 |
| [第 2 章　检查工具定义和 JSONL 数据](chapters/02-data.md) | 找出合法枚举里的错误部门 |
| [第 3 章　跑原模型，读懂一次工具调用](chapters/03-baseline.md) | 生成 `base.jsonl`，追踪一封模拟邮件 |
| [第 4 章　拆开多轮对话，核对训练标签](chapters/04-mask.md) | 看清三个目标各自从哪里开始 |
| [第 5 章　挂上 LoRA，完成两步 SFT](chapters/05-sft.md) | 保存适配器，读懂参数量、日志和验证结果 |
| [第 6 章　合并权重，重载并收集错误](chapters/06-merge.md) | 比较合并前后输出，生成 8 条采样记录 |
| [第 7 章　准备偏好对，训练第二个适配器](chapters/07-dpo.md) | 辨认正负例、核对结束符并运行 DPO |
| [第 8 章　逐题比对三阶段结果](chapters/08-score.md) | 区分漏调、错参、措辞差异与实际退化 |
| [第 9 章　用反例检查自己的改动](chapters/09-tests.md) | 逐个读懂测试，练习增加一条回归用例 |

各章的 Python 片段配合源码阅读，运行时用章首命令调用完整脚本。遇到陌生函数，按[函数索引](函数索引.md)跳到讲解和对应源码。

## 核对训练目录

`sft/` 挂在原模型上，`dpo/` 挂在合并后的 `merged/` 上。表中的文件和目录都在 `$run` 下。自己跑实验时用新目录，保留随附的 `records/` 作对照。

| 你要做的事 | 要用的输入 | 成功后得到 |
| --- | --- | --- |
| 原模型评测 | `$model` | `base.jsonl` |
| 监督微调 | `$model` 和 SFT 数据 | `sft/` |
| 合并 | 同一原模型和 `sft/` | `merged/` |
| SFT 评测、采样 | `merged/` | `sft.jsonl`、`mine.jsonl` |
| 偏好训练 | `merged/` 和偏好对 | `dpo/` |
| DPO 评测 | `merged/` 加 `dpo/` | `dpo.jsonl` |
| 三阶段比较 | 三个阶段的 JSONL | 终端逐题打印结果 |

<details>
<summary>重新打开终端后恢复变量</summary>

在 `proj3-LoRA-Lab/` 内执行。把 `$model` 和 `$run` 设为上次使用的模型和目录。

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = "1"
$py = ".\.venv\Scripts\python.exe"
$model = "Qwen/Qwen3-0.6B"
$run = "runs/demo"
```

> **macOS / Linux 提示**：对应设置 `py=".venv/bin/python"`、`model="Qwen/Qwen3-0.6B"`、`run="runs/demo"`，把文中的 `& $py` 替换为 `"$py"`，PowerShell 管道片段改成 `cat <<'EOF' | "$py" -` 即可。

</details>

## 文件放在哪里

| 目录 | 用法 |
| --- | --- |
| [data](data/) | 工具定义、示范对话、偏好对、采样题和测试题 |
| [src](src/) | 数据处理、训练、推理和评分脚本 |
| [tests](tests/) | 不加载模型的回归测试 |
| [records](records/) | 随附参考结果，仅供读取和对照 |
| `runs/demo` | 自己的训练和生成结果。仅在 `compare` 重算随附成绩时使用 `--out records` |
