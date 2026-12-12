# Proj 2 · 从零手搓 miniGPT（预训练、现代架构与全参数 SFT）

使用纯 Python + PyTorch 从零手写一个 **17.6M 参数的 Decoder-only 语言模型（miniGPT）**，在单卡 GPU 上基于 TinyStories 英文短故事完成预训练，并系统对比 **Base GPT（绝对位置编码 + LayerNorm）vs Modern GPT（RoPE + RMSNorm）** 架构消融、**KV Cache 推理加速**与 **Temperature / Top-K / Top-P** 四种解码策略。接着做[全参数 SFT 阅读问答实验](#全参数-sft-阅读问答实验)，用同一篇故事检查微调前后模型的回答。

> **开源仓库说明**：本项目为**简历 1 号硬核项目**（Day 11–19，34 小时），完整公开数据下载清洗、手写因果多头注意力、RoPE + RMSNorm 现代架构、AMP 混合精度与断点续训、KV Cache 测速、全参数 SFT、11 项单元测试及 11 篇逐文件精读讲义。建议阅读讲义后自行手写核心模块（尤其是 `attention.py` 前向计算切勿让 AI 代写）。

---

## 本地交互演示

先按下文准备数据，训练至少一种架构。页面读取 `checkpoints/modern/best_model.pth` 或 `checkpoints/gpt2/best_model.pth`。首次使用 GPT-2 分词器时可能需要联网。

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

**课堂实测配置**　这次沿用本地演示基座，预训练参数为 `--arch modern --max-steps 1500 --batch-size 16`。复现实验可在新目录按此参数预训练，接着按上面默认命令运行。若使用演示文件 `checkpoints/modern/demo-1500.pth`，给训练和评测两条命令都追加 `--checkpoint checkpoints/modern/demo-1500.pth`。下文双架构消融使用另一轮 3,000 步预训练，两组 PPL 要分开读。

12,000 道训练题，每批 32 题加一段 32 token 的 TinyStories 训练片段。问答行只监督答案和结束符，原故事行保留连续预测目标。全量 **17,587,712** 个参数，AdamW 峰值学习率 `2e-4`，种子 42。RTX 5060 Laptop GPU 上用 BF16 跑完 3,200 步，训练循环用时 **131.46 秒**。每 200 步用 400 道验证题选优，最低答案损失为 **0.00201**，出现在第 3,200 步。

| 同一对权重 | 微调前 | 微调后 | 怎么读 |
| --- | ---: | ---: | --- |
| 原问法完全匹配 | 0/400 | **400/400** | 新事实组合，沿用训练问法 |
| 改写后完全匹配 | 0/400 | **234/400** | 同题换问法，人物、地点、颜色、物品各答对 100、15、56、63 题 |
| TinyStories 测试 PPL ↓ | 14.05 | **30.71** | 续写预测变差，保留原权重便于回测 |

![微调问答表现、损失、分题型改写对照与 TinyStories 回测](checkpoints/sft/performance.png)

每篇测试故事出四题，共 100 篇。贪心生成最多 8 个 token，忽略大小写、首尾空白和句末 `.!?` 后比较整个回答。**固定模板下的满分不能代表开放域阅读能力**。点开[逐题结果](checkpoints/sft/predictions.json)，找一条答错的地点题，试着解释模型为什么会答成人名。

[训练日志](checkpoints/sft/metrics.json) · [评测明细](checkpoints/sft/evaluation.json) · [首轮失败与复盘](docs/11_evaluate_sft.md) · [标签与优化器单测](tests/test_sft.py)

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
| Step 3 | [src/dataset.py](src/dataset.py) | [docs/03_dataset.md](docs/03_dataset.md) | `np.memmap` 零拷贝与 `(x, y)` 错位 1 步批次构造。 |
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

### 1. 双架构消融对照：Base GPT vs Modern GPT（RoPE + RMSNorm）

| 架构模式 | 总参数量（主体） | 初始 Val Loss | Step 300 Val PPL | 最佳 Val Loss (PPL) | **最终 Test Loss (PPL)** | 训练耗时 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base GPT (`gpt2`: AbsPos + LayerNorm) | 17.65M (4.72M) | 10.8983 | 34.83 | 2.2461 (`9.45`) | 2.2801 (`9.78`) | 753.1 s | 5,084.5 MB |
| **Modern GPT (`modern`: RoPE + RMSNorm)** | **17.59M (4.72M)** | **10.8662** | **24.70** | **2.1836 (`8.88`)** | **2.2143 (`9.16`)** | 801.1 s | 5,162.6 MB |

![Base GPT 与 Modern GPT 验证对比曲线](checkpoints/comparison_curve.png)

![Modern GPT 训练损失与学习率曲线](checkpoints/modern/learning_curve.png)

### 2. KV Cache 推理加速基准（`Modern GPT`，贪心输出 100% 数值等价）

| 运行设备 | 生成长度 | 无 Cache 耗时 | 有 Cache 耗时 | 无 Cache 吞吐 | 有 Cache 吞吐 | 加速比 | 数值一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| CPU（算力受限） | 64 tokens | 2,539.19 ms | 899.80 ms | 25.2 tok/s | 71.1 tok/s | **2.82x** | 是 |
| CPU（算力受限） | 128 tokens | 5,767.81 ms | 1,772.28 ms | 22.2 tok/s | 72.2 tok/s | **3.25x** | 是 |
| CPU（算力受限） | 220 tokens | 11,449.46 ms | 3,086.11 ms | 19.2 tok/s | **71.3 tok/s** | **3.71x** | 是 |
| RTX 5060 GPU（B=1） | 64 tokens | 1,139.49 ms | 1,125.15 ms | 56.2 tok/s | 56.9 tok/s | 1.01x | 是 |
| RTX 5060 GPU（B=1） | 128 tokens | 2,331.53 ms | 2,084.94 ms | 54.9 tok/s | 61.4 tok/s | 1.12x | 是 |
| RTX 5060 GPU（B=1） | 220 tokens | 4,491.90 ms | 3,990.32 ms | 49.0 tok/s | 55.1 tok/s | 1.13x | 是 |

![KV Cache 延迟与加速比柱状图](checkpoints/kv_cache_speedup.png)

### 3. 四个必讲的课堂深度观察点

1. **为什么 `Modern GPT` 参数更少（减少 65,536 个 `wpe` 参数），反而收敛更快、Test PPL 低了 6.3%？**
   * 绝对位置编码 `wpe` 让模型必须从零死记“第 17 位和第 21 位有什么关系”，在 142 万 token 的小语料上泛化慢；
   * **RoPE** 直接通过旋转把**相对距离 $m - n$** 作为归纳偏置写进每一层注意力的 $Q \cdot K$ 点积，因此仅训到第 300 步就把 Val PPL 从 `34.83` 压到 **`24.70`**（领先 29%），并在全部 3,000 步全程压制基线。
2. **为什么 17.6M 小模型（权重仅 71 MB）训练峰值显存却达到 5.1 GB？**
   * `wte` 与 `lm_head` 共享的词表高达 `50,257`，单批 `(32, 256, 50257)` 的 logits 及交叉熵反向缓冲就占去超过 3 GB 激活显存。若显存紧张，改用 `--batch-size 16 --grad-accum-steps 2` 即可在不改变有效批大小的前提下显存减半——直接呼应 **Proj 3 显存精算与梯度累积**。
3. **为什么 KV Cache 在 CPU 上提速 `3.71x`，在单条 GPU 上仅 `1.13x`？（408 计组硬核洞察）**
   * CPU 属于算力受限，KV Cache 将生成复杂度从 $O(N^3)$ 压到 $O(N^2)$，吞吐稳锁 `71+ tok/s`；
   * 17.6M 小模型在 `batch_size=1, T≤256` 的 GPU 上属于 **Kernel Launch 受限**（每步几十个微小 CUDA Kernel 的调度延迟远大于矩阵乘本身），揭示了生产推理引擎必须结合 **KV Cache + Batching + CUDA Graph** 的底层原因（详见 [docs/07_generate.md](docs/07_generate.md)）。
4. **自然衔接 Proj 3（LoRA 微调 Qwen2.5）**：
   * 本项目每层注意力中的 `q_proj`、`k_proj`、`v_proj`、`o_proj`（共 `1.57M`）和 MLP 中的 `fc_up`/`fc_down`（共 `3.15M`）与真实开源大模型一一对应；下一阶段我们将在魔搭平台对 `Qwen2.5` 的这些投影层挂接 LoRA 适配器，打造“408 考研错题解析助手”。

---

## 真实生成样张与局限性分析

以下均为 `checkpoints/modern/best_model.pth` 在同一提示词 `"Once upon a time, a little girl named Lily"`（种子 `42`）下的真实输出（完整记录见 [checkpoints/modern/samples.json](checkpoints/modern/samples.json)）：

| 解码策略 | 真实生成节选 | 教学观察 |
| --- | --- | --- |
| **Greedy (`T=0.0`)** | `Once upon a time, a little girl named Lily went to the park with her mom. They saw a big tree with a pretty flower. Lily wanted to pick the flower, but her mom said, "No, Lily. It is not safe." ... When the ball got close, Lily saw a little girl named Lily... Lily and Lily looked for the ball together.` | 前半段语法与双引号对话极稳，但后半段出现典型的贪心复读（`Lily saw a little girl named Lily`）。 |
| **Conservative (`T=0.7, Top-K=40`)** | `Once upon a time, a little girl named Lily went to the store with her mom. ... Lily saw a big, red ball. She wanted to play with it, but her mom said, "No, Lily. It is not safe." ... In the end, Lily learned that sometimes it's better to play with her friends than to play with things. The moral of the story is to be kind and` | 句式丰富、段落完整、具备故事寓意收尾；但也暴露了 17.6M 小模型的常识短板（中段写了 `put the ball in the oven to clean it`）。 |
| **Nucleus (`T=0.85, Top-P=0.90`)** | `Once upon a time, a little girl named Lily went to the store with her mom. They had a fun day at the store. ... Lily asked her mom, "Can I help you open the jar, Mom?" Her mom said, "Yes, you can."` | 对话流畅度高，但仍出现局部逻辑重复（`put the jar in the jar`）。 |
| **High-Temp (`T=1.25, Top-P=0.95`)** | `...something magical in theDr spicy Kim make the flashlight... guessed the rightubby stranger was done.` | 温度过高拉平长尾分布，把低概率子词碎片抽入，导致拼词与语法断裂——直观展示为何工业推理很少把温度设到 `1.2` 以上。 |

> **诚实的模型能力边界**：在仅 1.42M tokens 上从零预训练 13 分钟的 17.6M 模型，已经掌握了流畅的英文语法、对话引号配对和三段式故事骨架，但还不具备真实世界常识推理能力——这也说明了为何大模型必须依赖**海量预训练语料 + 参数规模扩展（Scaling Law）**，并在垂直场景中通过 **Proj 3 的预训练底座 + LoRA 微调** 获取专业知识。

---

## 常见排错

* 微调提示权重不匹配时，核对 `checkpoints/sft/metrics.json` 的 `base` 字段和训练时指定的文件。替换模型后重新评测，并重启演示。若显存不足，给微调命令加 `--batch-size 8`，同时注意每批复习片段的相对占比会上升。

* 出现 `No module named src`：确认终端位于 `proj2-minigpt/` 根目录，并用 `python -m src.<模块名>` 运行。
* 出现 `RuntimeError: view size is not compatible with input tensor's size and stride`：多头合并 `out.transpose(1, 2)` 后漏了 `.contiguous()`，请改为 `out.transpose(1, 2).contiguous().view(B, T, C)`。
* GPU 训练报显存 OOM：默认 `batch_size=32` 峰值约 `5.1 GB`；改为 `python -m src.train --arch modern --batch-size 16 --grad-accum-steps 2` 即可显存减半且保持完全等价的有效批大小。
* 魔搭 / 国内环境拉取 `tiktoken` 或 TinyStories 超时：`prepare_data.py` 已内置 `hf-mirror.com` 自动切换；若 `tiktoken` 首次缓存下载慢，可提前配置环境变量 `TIKTOKEN_CACHE_DIR` 或由讲师统一分发缓存目录。
* 提交前确认语料与权重未入库：运行 `git check-ignore data/train.bin checkpoints/modern/best_model.pth` 并用 `git status` 复核。
