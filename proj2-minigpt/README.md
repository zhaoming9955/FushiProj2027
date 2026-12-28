# Proj 2 · 从零手搓 miniGPT（预训练、现代架构与全参数 SFT）

用 Python 和 PyTorch 写一个只有解码器的 GPT，约 1760 万个参数。在单卡 GPU 上用 TinyStories 训练它续写英文故事，再做[全参数 SFT 阅读问答实验](#全参数-sft-阅读问答实验)。

这是第一个简历项目，安排在 Day 11–19，共 34 小时。11 篇讲义从数据清洗讲到 AMP 训练、断点续训和问答评测，另有 11 项单元测试。

实验对比 Base GPT（绝对位置编码、LayerNorm）和 Modern GPT（RoPE、RMSNorm），也会测 KV Cache 的速度，比较贪心解码、Temperature、Top-K 和 Top-P 的续写结果。

建议自己写一遍 `attention.py` 的前向计算，试着解释每个位置为什么看不到后文。

## 从固定窗口到因果自注意力

John 去了学校，Rose 去了公园。面对 `Who went to the park?`，预训练模型接着编起了对白。用故事和问答做完监督微调（SFT），再给它同一道题，模型只写了 **Rose**。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/05-model-2.svg#still">
  <img width="100%" src="../assets/progression/05-model-2.svg" alt="John 去学校，Rose 去公园。问谁去了公园，六层 miniGPT 回答 Rose。棕色回路表示新词元接回输入。">
</picture>

Proj 1 把最近 16 个字符拼成一个长向量。这里用 BPE 把文本切成词元，再送进六层 Transformer，最多一次读入 256 个词元。每层的四个注意力头都只能看当前位置和前文，接着由 MLP 分别处理各个位置。两次计算都通过残差连接加回各自的输入。

生成时，新词元仍然要接回输入。打开 KV Cache，模型就能复用前文的键和值。图中连接 `park` 和 `Rose` 的弧线标出了故事里的线索。这次实验没有测量注意力权重。

测试集有 100 篇双人合成故事，每篇出 4 道题。保持故事和答案不变，再把这 400 道题各改写一次。图中每个实色方格代表一道答对的题。评分时忽略大小写、首尾空白和末尾的英文句号、问号、叹号，再比对整个答案。

<picture>
  <source media="(max-width: 720px)" srcset="../assets/progression/06-result-2-mobile.svg">
  <img width="100%" src="../assets/progression/06-result-2.svg" alt="微调后，400 道原题全部答对，改写后答对 234 道。">
</picture>

微调前，两组题都得了零分。微调后，沿用训练时的问法，模型答对了全部 400 道题。换一种问法后，只答对了 234 道。

<a id="calculation"></a>

### 从一行概率到多行注意力

Proj 1 的 Bigram 用相邻字符统计下一个字符的概率。这里每一行表示一个查询位置，每一列表示一个可供它读取的键。图中展示单个注意力头，叉号标出未来位置。输入从 3 个词元长到 5 个，右边复用历史的键和值，每新增一个词元只需要计算最新一行分数。浅色区域表示跳过的旧行，缓存里存的是 K 和 V。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/13-kv.svg#still">
  <img width="100%" src="../assets/progression/13-kv.svg" alt="读完三个词元后逐个加入两个词元。第 5 个位置到来时，全量注意力分数形状是 5×5，缓存解码只算新的一行 1×5。">
</picture>

[对照本节讲义](docs/07_generate.md) · [下一段 · 观察低秩投影](../proj3-LoRA-Lab/README.md#calculation)

## 本地交互演示

按下文准备数据，训练至少一种架构。页面读取 `checkpoints/modern/best_model.pth` 或 `checkpoints/gpt2/best_model.pth`。首次使用 GPT-2 分词器时可能需要联网。

在本项目目录激活虚拟环境，运行 `python demo.py`，浏览器会自动打开本机页面。输入英文故事开头，切换 Greedy、Top-K、Top-P 或高温采样。选 Greedy 并固定长度，分别开关 KV Cache，观察输出和本机耗时。

完成[全参数 SFT 阅读问答实验](#全参数-sft-阅读问答实验)后，切换到「阅读问答」可选题或改写故事和问题。「微调前后对比」按文件指纹找回本轮基座，同题实时推理。示例会对照参考答案，自定义题由你判断。试试「地点」和「地点改写」，并解释为什么第二次回答错了。

![同一道阅读题的预训练与微调回答](sft-demo.png)

<details>
<summary>展开故事续写界面</summary>

![项目交互演示截图](demo.png)

截图使用本机训练 1,500 步的 Modern GPT 演示权重。页面显示本次生成的实际耗时，正式测速使用下文的基准命令。

</details>

页面共用仓库根目录的 [demo_ui](../demo_ui/)，请保留该目录。运行时保持终端开启，按 Ctrl+C 停止。若新增权重，重启演示即可。端口占用时可用 `python demo.py --port 0` 自动选择空闲端口。

## 环境准备与运行（统一使用本地 `.venv`）

在 `proj2-minigpt/` 根目录打开终端（Windows PowerShell 或云端魔搭 PAI-DSW / AutoDL Linux 均可），在项目目录下创建并激活专属 `.venv` 虚拟环境（支持 Python 3.9–3.12）：

**Windows PowerShell：**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# 若需使用本机 NVIDIA GPU（如 RTX 50 系列需 CUDA 12.8），按 PyTorch 官网补装 CUDA 版 torch：
# python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
nvidia-smi
```

**Linux / macOS（含云端 PAI-DSW / AutoDL）：**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
nvidia-smi
```

> **Windows 终端提示**：若 `.\.venv\Scripts\Activate.ps1` 提示“禁止运行脚本”，执行一次 `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`；也可以不激活环境，直接用 `.\.venv\Scripts\python.exe` 运行下文命令。
> **云端 Linux 运维提示**：在魔搭 PAI-DSW / AutoDL 上启动训练前，建议先执行 `tmux new -s train` 开启后台会话，防止本地断网中断训练；断线重连后用 `tmux attach -t train` 回到训练终端。

在项目根目录统一使用 `python -m src.<模块名>` 运行各阶段任务：

```bash
# 1. 逐模块冒烟自测与 5 项核心单元测试（CPU 即可秒过）
python -m src.config
python -m src.prepare_data --self-test
python -m src.dataset
python -m src.attention
python -m src.model
python -m unittest tests/test_attention.py -v
python -m src.train --smoke-test
python -m src.generate --smoke-test

# 2. 下载并制备 TinyStories 158 万 BPE tokens 数据集（自动尝试国内镜像）
python -m src.prepare_data

# 3. 单卡 GPU 双架构对照预训练（默认 3,000 步；显存 < 6GB 可改为 --batch-size 16 --grad-accum-steps 2）
python -m src.train --arch gpt2
python -m src.train --arch modern

# 4. 推理验收：KV Cache 加速基准、4 种解码策略对比、终端交互续写
python -m src.generate --checkpoint checkpoints/modern/best_model.pth --benchmark-kv --device cpu
python -m src.generate --checkpoint checkpoints/modern/best_model.pth --benchmark-kv
python -m src.generate --checkpoint checkpoints/modern/best_model.pth --demo-sampling
python -m src.generate --checkpoint checkpoints/modern/best_model.pth
```

交互续写模式下输入英文故事开头（如 `Once upon a time, a brave little dog`）按回车即可生成，输入 `q`、`quit` 或 `exit` 退出。

---

## 全参数 SFT 阅读问答实验

第 7 步的模型擅长往下写。第 8–11 步继续用这个解码器，教它读两句英文，回答人物、地点、颜色、物品四类问题。**监督微调（SFT）** 用带参考答案的题目示范怎样回答。**全参数** 表示模型所有可训练参数都交给优化器，包括词嵌入、注意力、MLP 和归一化层。

先完成 `python -m src.prepare_data` 与 `python -m src.train --arch modern`。下列命令默认读取 `checkpoints/modern/best_model.pth`，另存 `checkpoints/sft/best_model.pth`。公开仓库保留实测图表和逐题记录，训练权重由本机生成。请先备份需要保留的旧实验目录。

```bash
python -m src.prepare_sft
python -m src.sft_dataset
python -m unittest discover -s tests -v
python -m src.sft_train
python -m src.evaluate_sft
python demo.py
```

**课堂实测配置**　这次沿用本地演示基座，预训练参数为 `--arch modern --max-steps 1500 --batch-size 16`。复现实验可在新目录按此参数预训练，接着按上面默认命令运行。若使用演示文件 `checkpoints/modern/demo-1500.pth`，给训练和评测两条命令都追加 `--checkpoint checkpoints/modern/demo-1500.pth`。下文的架构对比使用另一轮 3,000 步预训练，两组 PPL 要分开读。

12,000 道训练题，每批 32 题加一段 32 token 的 TinyStories 训练片段。问答行只监督答案和结束符，原故事行保留连续预测目标。全量 **17,587,712** 个参数，AdamW 峰值学习率 `2e-4`，种子 42。RTX 5060 Laptop GPU 上用 BF16 跑完 3,200 步，训练循环用时 **131.46 秒**。每 200 步用 400 道验证题选优，最低答案损失为 **0.00201**，出现在第 3,200 步。

| 同一对权重 | 微调前 | 微调后 | 怎么读 |
| --- | ---: | ---: | --- |
| 原问法完全匹配 | 0/400 | **400/400** | 新事实组合，沿用训练问法 |
| 改写后完全匹配 | 0/400 | **234/400** | 同题换问法，人物、地点、颜色、物品各答对 100、15、56、63 题 |
| TinyStories 测试 PPL ↓ | 14.05 | **30.71** | 续写预测变差，保留原权重便于回测 |

![微调问答表现、损失、分题型改写对照与 TinyStories 回测](checkpoints/sft/performance.png)

评测用贪心解码，每题最多生成 8 个词元。100 道地点题里，原问法全对，改写后只答对 15 道。打开[逐题结果](checkpoints/sft/predictions.json)，能看到模型把一些地点答成了人名。

[训练日志](checkpoints/sft/metrics.json) · [评测明细](checkpoints/sft/evaluation.json) · [首轮失败与复盘](docs/11_evaluate_sft.md) · [标签与优化器单测](tests/test_sft.py)

**下一步 · [从回答问题到调用 Bash](../proj3-LoRA-Lab/)**　Rose 的名字就在故事里。换成读日志的题目，模型只能看到任务和文件名。你会让 Qwen3-1.7B 写一条命令，由评测程序在两份日志上验证输出。没有显卡也能读报告、对照错题。

---

## 准备数据

运行 `python -m src.prepare_data` 会自动流式拉取开源英文短故事集 [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories)（`TinyStoriesV2-GPT4-valid.txt` 前 `6.50 MB`，优先国内 `hf-mirror.com`，失败自动切官方源），执行**首尾残句拦截 -> 文档级归一化去重 -> 按篇 90% / 5% / 5% 防泄漏划分 -> `tiktoken` (`gpt2`, `V = 50257`) 编码并篇末拼接 `<|endoftext|>` -> `np.uint16` 二进制落盘**（原始文本与 `.bin` 均由 `.gitignore` 排除，避免上传大数据集）。也支持通过 `--input <你的UTF-8文本>` 替换任意自定义语料。

实测制备统计（总计保留 **7,987 篇**故事，过滤上游首行残句 1 篇、过短 1 篇，共 **1,579,913 BPE tokens**）：

| 数据集 | 故事篇数 | BPE Token 数 | 平均篇长（tokens/篇） | `.bin` 体积 | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| `data/train.bin` | 7,189 | 1,423,435 | 198.0 | 2.85 MB | 随机采窗训练梯度更新 |
| `data/val.bin` | 399 | 78,886 | 197.7 | 0.16 MB | 确定性全量扫描选优 |
| `data/test.bin` | 399 | 77,592 | 194.5 | 0.16 MB | 训练结束后单次最终评估 |

---

## 学习路径与配套文档

* **开工前必读**：[PREREQUISITES.md](PREREQUISITES.md)（Self-Attention 直觉、$\sqrt{d_k}$ 方差推导、全程张量形状表与新解锁语法）
* **开发路线图**：[DEVELOPMENT.md](DEVELOPMENT.md)（项目地图、Day 11–19 排期、接口口径与复试高频追问）

| 阶段 | 参考代码 | 逐文件精读讲义 | 观察重点 |
| --- | --- | --- | --- |
| Step 1 | [src/config.py](src/config.py) | [docs/01_config.md](docs/01_config.md) | `@dataclass` 配置校验与 $12 L d^2 + V d$ 参数量估算。 |
| Step 2 | [src/prepare_data.py](src/prepare_data.py) | [docs/02_prepare_data.md](docs/02_prepare_data.md) | 过滤残句、去重防泄漏、`tiktoken` BPE 与 `uint16` 落盘。 |
| Step 3 | [src/dataset.py](src/dataset.py) | [docs/03_dataset.md](docs/03_dataset.md) | 用 `np.memmap` 按需读取，分批转换类型。目标 `y` 比输入 `x` 向后错一位。 |
| Step 4 | [src/attention.py](src/attention.py) + [tests/test_attention.py](tests/test_attention.py) | [docs/04_attention.md](docs/04_attention.md) | **禁 AI 代写**：显式 `q/k/v/o_proj`、多头拆合、因果零泄漏双单测、RoPE 与 KV Cache。 |
| Step 5 | [src/model.py](src/model.py) | [docs/05_model.md](docs/05_model.md) | `RMSNorm`、Pre-LN Block、权重共享、残差缩放初始化与 AdamW 2D/1D 分组。 |
| Step 6 | [src/train.py](src/train.py) | [docs/06_train.md](docs/06_train.md) | Cosine LR Warmup、AMP（BF16/FP16）、梯度裁剪、断点续训与双曲线对比。 |
| Step 7 | [src/generate.py](src/generate.py) | [docs/07_generate.md](docs/07_generate.md) | Greedy / Temp / Top-K / Top-P 解码与 KV Cache 等价性及加速实测。 |
| Step 8 | [src/prepare_sft.py](src/prepare_sft.py) | [08 · 出阅读题](docs/08_prepare_sft.md) | 按事实拆分数据，同题改写。 |
| Step 9 | [src/sft_dataset.py](src/sft_dataset.py) | [09 · 监督标签](docs/09_sft_dataset.md) | 手算错位，保留第一个答案 token 与 EOS。 |
| Step 10 | [src/sft_train.py](src/sft_train.py) | [10 · 全参数微调](docs/10_sft_train.md) | 检查参数覆盖、按有效标签算损失、复习原故事。 |
| Step 11 | [src/evaluate_sft.py](src/evaluate_sft.py) | [11 · 微调评测](docs/11_evaluate_sft.md) | 自由生成判分，比较问法、题型和原故事 PPL。 |

---

## 实验结果与教学解读

实测环境：Python 3.9.25、PyTorch 2.8.0+cu128、NumPy 2.0.2、tiktoken 0.14.0、Matplotlib 3.9.4，显卡 **NVIDIA GeForce RTX 5060 Laptop GPU（8 GB）**。两组架构共用种子 `42`、上下文 `block_size=256`、`n_layer=6`、`n_head=4`、`n_embd=256`（`head_dim=64`）、`batch_size=32`（每步 `8,192` tokens）、`max_steps=3000`（总计 `24.58M` token 更新）、`lr=6e-4 -> 6e-5`（Warmup `150` 步）、`weight_decay=0.1`、`grad_clip=1.0`、`AMP bfloat16`。

### 1. Base GPT 与 Modern GPT 的架构对比

| 架构模式 | 总参数量（主体） | 初始 Val Loss | Step 300 Val PPL | 最佳 Val Loss (PPL) | **最终 Test Loss (PPL)** | 训练耗时 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base GPT (`gpt2`: AbsPos + LayerNorm) | 17.65M (4.72M) | 10.8983 | 34.83 | 2.2461 (`9.45`) | 2.2801 (`9.78`) | 753.1 s | 5,084.5 MiB |
| **Modern GPT (`modern`: RoPE + RMSNorm)** | **17.59M (4.72M)** | **10.8662** | **24.70** | **2.1836 (`8.88`)** | **2.2143 (`9.16`)** | 801.1 s | 5,162.6 MiB |

![Base GPT 与 Modern GPT 验证对比曲线](checkpoints/comparison_curve.png)

![Modern GPT 训练损失与学习率曲线](checkpoints/modern/learning_curve.png)

### 2. Modern GPT 开关 KV Cache 的贪心解码测速

| 运行设备 | 生成长度 | 无 Cache 耗时 | 有 Cache 耗时 | 无 Cache 吞吐 | 有 Cache 吞吐 | 加速比 | 输出词元序列一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| CPU（B=1） | 64 tokens | 2,539.19 ms | 899.80 ms | 25.2 tok/s | 71.1 tok/s | **2.82x** | 是 |
| CPU（B=1） | 128 tokens | 5,767.81 ms | 1,772.28 ms | 22.2 tok/s | 72.2 tok/s | **3.25x** | 是 |
| CPU（B=1） | 220 tokens | 11,449.46 ms | 3,086.11 ms | 19.2 tok/s | **71.3 tok/s** | **3.71x** | 是 |
| RTX 5060 GPU（B=1） | 64 tokens | 1,139.49 ms | 1,125.15 ms | 56.2 tok/s | 56.9 tok/s | 1.01x | 是 |
| RTX 5060 GPU（B=1） | 128 tokens | 2,331.53 ms | 2,084.94 ms | 54.9 tok/s | 61.4 tok/s | 1.12x | 是 |
| RTX 5060 GPU（B=1） | 220 tokens | 4,491.90 ms | 3,990.32 ms | 49.0 tok/s | 55.1 tok/s | 1.13x | 是 |

![KV Cache 延迟与加速比柱状图](checkpoints/kv_cache_speedup.png)

### 3. 从实验记录读出四个细节

1. **训练步数和耗时要分开看。** 第 300 步，Base 的验证集 PPL 为 `34.83`，Modern 为 `24.70`。训练 3,000 步后，Modern 的测试集 PPL 低约 6.3%，整次训练却多用了 48 秒。
   Modern 用 RoPE 把相对位置信息引入注意力计算，省去了绝对位置表 `wpe` 的 65,536 个参数。它还把 LayerNorm 换成了 RMSNorm。要单独测出 RoPE 的贡献，还需要固定归一化方式再做对照。

2. **训练时，显存里还要放梯度、优化器状态和中间结果。** 默认设置下，输出分数张量的形状为 `(32, 256, 50257)`，分别对应批大小、序列长度和词表大小。Modern 本次训练的峰值显存为 5,162.6 MiB。

3. **开关缓存，生成的词元逐个相同。** 生成 220 个词元时，CPU 和 RTX 5060 的加速比分别为 `3.71×` 和 `1.13×`。表中比较了生成耗时和输出序列，无法据此判断每一步的浮点计算是否完全相同。
   [增量解码讲义](docs/07_generate.md)里可以看到，生成下一个词元时，模型只需为新位置计算键和值，前文的部分可以复用。

4. **六层中的投影参数合计约 472 万个。** 注意力的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 共约 157 万个参数，MLP 的 `fc_up` 和 `fc_down` 共约 315 万个。在 [Proj 3 的 LoRA 实验](../proj3-LoRA-Lab/docs/05_code_train.md)里，你会在 Qwen3 中认出这四个注意力投影，给它们加上可训练的小矩阵。

---

## 真实生成样张与局限性分析

下面四段都来自预训练 3,000 步的 Modern GPT，开头都是 `Once upon a time, a little girl named Lily`，随机种子为 `42`。[查看完整生成记录](checkpoints/modern/samples.json)

| 解码策略 | 真实生成节选 | 教学观察 |
| --- | --- | --- |
| **Greedy (`T=0.0`)** | `Lily saw a little girl named Lily. … Lily and Lily looked for the ball together.` | 公园里出现了第二个同名的小女孩。后面两个人一起找球。 |
| **Conservative (`T=0.7, Top-K=40`)** | `Then, she put the ball in the oven to clean it. … The moral of the story is to be kind and` | Lily 把球放进烤箱清洗。结尾写到 `and` 就停了。 |
| **Nucleus (`T=0.85, Top-P=0.90`)** | `She wanted to put the jar in the jar. … Her mom said, "Yes, you can. But remember, your help will help you."` | 前面写了把罐子放进罐子里，后面又出现了 `your help will help you`。 |
| **High-Temp (`T=1.25, Top-P=0.95`)** | `something magical in theDr spicy Kim make the flashlight. … guessed the rightubby stranger was done.` | `theDr` 和 `rightubby` 里都能看到不自然的拼接。这组还改了 Top-P，无法单独判断温度的影响。 |

读样本时，可以先看人物有没有换、动作合不合理，再看末句是否写完。前三段都生成了 160 个词元，最后一句都没有写完。

---

## 常见排错

* 微调提示权重不匹配时，核对 `checkpoints/sft/metrics.json` 的 `base` 字段和训练时指定的文件。替换模型后重新评测，并重启演示。若显存不足，给微调命令加 `--batch-size 8`，同时注意每批复习片段的相对占比会上升。

* 出现 `No module named src`：确认终端位于 `proj2-minigpt/` 根目录，并用 `python -m src.<模块名>` 运行。
* 出现 `RuntimeError: view size is not compatible with input tensor's size and stride`：多头合并 `out.transpose(1, 2)` 后漏了 `.contiguous()`，请改为 `out.transpose(1, 2).contiguous().view(B, T, C)`。
* 预训练时显存不足，可以试试 `python -m src.train --arch modern --batch-size 16 --grad-accum-steps 2`。每批处理 16 条序列，累积两批梯度再更新一次参数，有效批大小仍为 32。权重和优化器状态仍占显存，实际能省多少要看新的峰值记录。
* 魔搭 / 国内环境拉取 `tiktoken` 或 TinyStories 超时：`prepare_data.py` 已内置 `hf-mirror.com` 自动切换；若 `tiktoken` 首次缓存下载慢，可提前配置环境变量 `TIKTOKEN_CACHE_DIR` 或由讲师统一分发缓存目录。
* 提交前确认语料与权重未入库：运行 `git check-ignore data/train.bin checkpoints/modern/best_model.pth` 并用 `git status` 复核。
