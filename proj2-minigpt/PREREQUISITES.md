# Proj 2 开工前需要掌握的知识

这份讲义面向刚完成 Proj 0（408 四分类）和 Proj 1（Bigram / MLP 字符语言模型）的同学。Proj 2 是你的**简历 1 号硬核项目**：我们将用纯 Python + PyTorch 从零手写一个 **17.6M 参数的 miniGPT**，在单卡 GPU 上完成预训练，并升级到现代大模型架构（**RoPE + RMSNorm**）与 **KV Cache 推理加速**。

**动手前的最低要求**：
1. 已掌握 Proj 0–1 的核心流程：Embedding 查表、自回归滑窗下一词预测、交叉熵损失与 `torch.multinomial` 采样；
2. 能在本地或云端 GPU 终端（魔搭 PAI-DSW / AutoDL）使用[仓库共享环境](../README.md#五个项目共用一个环境)并执行 `python -m src.<模块名>`；
3. 愿意先在纸上推演张量形状，再逐行手敲核心 Attention 代码（不依赖 AI 整段复制）。

本阶段新引入的 Python 语法（`tuple` 解包、`@dataclass`、`transpose`/`contiguous`、`np.memmap`、Type Hints、`unittest`）都会在下文和对应精读讲义中边做边讲。

---

## 一、从一句英文故事看懂为什么需要 Transformer

在 Proj 1 中，你用定长窗口 MLP 预测下一个字符：窗口从 16 拉长到 32，仅第一层全连接就多出 65,536 个参数，而且窗口左边更早的内容完全“看不见”。如果把窗口换成 RNN 逐步传状态，又会出现串行无法并行训练、长距离梯度衰减的问题。

现在设想模型正在续写这样一句短故事：

> `"Once upon a time, a little girl named Lily lost her red ball. She looked everywhere until ___"`

要猜出横线处最可能是 `she` / `Lily` 还是 `it`，模型必须跨越十几个词，直接回看前面的 `"Lily"` 和 `"red ball"`。**Self-Attention（自注意力）** 就是一把“跨位置按需检索的加权字典”：

1. 每个位置的 token 向量同时生成三个角色：
   * **Query（$Q$）**：“我现在缺什么线索？”（相当于查表用的键）
   * **Key（$K$）**：“我身上有什么线索？”（相当于词典里的索引标签）
   * **Value（$V$）**：“如果命中我，我能提供什么语义信息？”（相当于词典里的值）
2. 用当前位置的 $Q$ 去和前面所有位置的 $K$ 做点积算相似度，经 Softmax 归一化为权重，再对对应的 $V$ 加权求和。
3. **关键约束（Causal Mask 因果掩码）**：预测第 $t$ 个位置的下一个词时，只能看位置 $0, 1, \dots, t$，绝对不能偷看 $t+1$ 及之后的未来词，否则训练时就会“作弊”。

### 1. 为什么从字符级升级到 BPE 子词分词（`tiktoken`）？
Proj 0 和 Proj 1 按单字切分，英文里 `"unbelievable"` 会被拆成 12 个字母，浪费大量上下文窗口。**BPE（Byte-Pair Encoding）** 会把高频相邻字节/字符对反复合并成常见词或词根（例如 `"Once upon a time"` 在 GPT-2 BPE 里只需 4 个 token `[7454, 2402, 257, 640]`），且底层回退到单字节，**永远不会出现 `<UNK>`**。

### 2. 为什么每层内部既要 Attention 又要 MLP，还要 Pre-LN 残差？
* **Attention 负责“跨位置搬运信息”**（token 与 token 之间交流）；
* **MLP 负责“单位置深度加工”**（把每个 token 的 $C$ 维特征升维到 $4C$ 做非线性变换再压回 $C$）；
* **Pre-LN 残差（`x = x + sublayer(norm(x))`）**：在 408 数据结构视角下，残差连接给计算图 DAG 修了一条直达底层的“梯度高速公路”。把归一化放在子层之前（Pre-LN）而非之后（Post-LN），能让梯度无需反复穿过非线性门控，深层网络训练更稳定。

---

## 二、手算小练习：为什么点积要除以 $\sqrt{d_k}$？（复试必考！）

先用 408 概率论推一遍，再写代码就再也不会忘：

假设单个注意力头的维度为 $d_k = 64$，向量 $q$ 和 $k$ 的每个分量相互独立，均值为 $0$、方差为 $1$：
* 每一对乘积 $q_i k_i$ 的均值为 $0$，方差为 $\operatorname{Var}(q_i k_i) = \operatorname{Var}(q_i)\operatorname{Var}(k_i) = 1$；
* 64 项相加得到点积 $s = \sum_{i=1}^{64} q_i k_i$，其方差放大为 **$d_k = 64$**，标准差为 **$\sqrt{64} = 8$**！

如果直接把方差为 64 的打分喂给 Softmax，极大值和次大值动辄相差几十，Softmax 会瞬间饱和成接近 `[1, 0, 0, ...]` 的尖刺，导致反向传播梯度几乎为 0（梯度消失）。

将点积除以 $\sqrt{d_k} = \sqrt{64} = 8$ 后：

$$\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = \frac{d_k}{(\sqrt{d_k})^2} = 1$$

方差重新拉回 $1$，Softmax 保持温和梯度。本项目默认 `n_embd = 256`、`n_head = 4`，特意让 `head_dim = 64`，这样 $\sqrt{d_k} = 8$ 正好是整数，方便课堂手算。

### 动手验证一次手算与多头变换
在开工写 `attention.py` 前，先在终端跑一遍这段 10 行脚本，亲眼看懂 `transpose` 后为何必须 `.contiguous()`：

```python
import torch

B, T, C = 2, 5, 8
n_head = 2
head_dim = C // n_head  # 4

x = torch.randn(B, T, C)
# 拆成多头：(2, 5, 8) -> (2, 5, 2, 4) -> (2, 2, 5, 4)
q = x.view(B, T, n_head, head_dim).transpose(1, 2)
print("多头形状:", q.shape, "是否内存连续:", q.is_contiguous())

# 合并多头：transpose 仅改步长(stride)不搬运内存，必须 contiguous() 后才能 view
merged = q.transpose(1, 2).contiguous().view(B, T, C)
print("合并后形状:", merged.shape, "与原张量完全相等:", torch.equal(x, merged))
```

> **联动 408 计组**：张量在内存中按行优先（Row-Major）连续排布。`transpose(1, 2)` 为了省时间，只交换了维度元数据（步长 stride），底层字节顺序没动，所以 `is_contiguous()` 变为 `False`；直接 `.view()` 会报错，必须先 `.contiguous()` 按新顺序重新拷贝一份连续内存。

---

## 三、全程张量形状追踪表（默认 17.6M 档位）

默写并记牢这张表（默认 `B=32`, `T=256`, `C=256`, `nh=4`, `hs=64`, `V=50257`）：

| 所处阶段 | 张量形状 | dtype | 含义说明 |
| --- | --- | --- | --- |
| `dataset.py` 采样输入 `x` | `(B, T)` = `(32, 256)` | `torch.int64` | 批内每条窗口的输入 token ID |
| `dataset.py` 采样目标 `y` | `(B, T)` = `(32, 256)` | `torch.int64` | `x` 整体右移 1 位的标准答案 |
| `wte(x)` (+ `wpe(pos)`) | `(B, T, C)` = `(32, 256, 256)` | `float` / `bf16` | 词向量（+ 绝对位置向量） |
| `q_proj(x)` 拆多头后 `q, k, v` | `(B, nh, T, hs)` = `(32, 4, 256, 64)` | `float` / `bf16` | 4 个头并行提取各自子空间特征 |
| 注意力打分 `q @ k^T / 8` | `(B, nh, T, T_kv)` = `(32, 4, 256, 256)` | `float32` | 第 `i` 行第 `j` 列为位置 `i` 对 `j` 的相关度 |
| 加权求和 `attn @ v` | `(B, nh, T, hs)` = `(32, 4, 256, 64)` | `float` / `bf16` | 按注意力权重聚合过去的信息 |
| 合并多头 + `o_proj` | `(B, T, C)` = `(32, 256, 256)` | `float` / `bf16` | 融合 4 个头的结果回到残差主干 |
| MLP 升维与降维 | `(B, T, 4C)` -> `(B, T, C)` | `float` / `bf16` | 256 -> 1024 -> 256 逐位置非线性变换 |
| `lm_head(x)` 最终打分 `logits` | `(B, T, V)` = `(32, 256, 50257)` | `float` / `bf16` | 每个位置对全词表的未归一化得分 |

---

## 四、本阶段新解锁的 Python 与 PyTorch 核心 API

| 语法 / API | 本项目用途 | 408 / 工程直觉类比 |
| --- | --- | --- |
| `@dataclass` | `src/config.py` 定义 `GPTConfig` | 自动生成 `__init__` 与打印方法的配置结构体（C `struct`） |
| `B, T, C = x.shape` | 拆解张量三维形状 | 元组解包，一眼看清批大小、序列长和通道数 |
| `np.memmap(..., mode="r")` | `src/dataset.py` 零拷贝读 `.bin` | 408 OS 虚拟内存 `mmap`，按页按需载入磁盘数据 |
| `self.register_buffer(...)` | 注册下三角因果掩码与 RoPE 缓存 | 随模型一起 `.to(device)` 迁移，但**不是**可训练参数 |
| `.transpose(1, 2).contiguous().view(...)` | 多头注意力合并维度 | 408 计组行优先内存重排后再按新视图切分 |
| `torch.amp.autocast` + `GradScaler` | GPU 混合精度加速训练 | 矩阵乘用 BF16/FP16 提速省显存，主权重与 Softmax 保持 FP32 防溢出 |
| `torch.nn.utils.clip_grad_norm_` | 限制全局梯度 L2 范数 ≤ 1.0 | 防止偶发坏批次造成梯度爆炸冲垮权重 |
| `python -m unittest ... -v` | 运行 `tests/test_attention.py` | 自动化回归测试，证明未来位置信息零泄漏 |

### 云端 Linux GPU 极简运维补充（魔搭 PAI-DSW / AutoDL）
在云端租卡跑训练时，只需额外记住两条命令：
* `nvidia-smi`：查看 GPU 型号、显存占用与利用率（若想每秒刷新一次，用 `watch -n 1 nvidia-smi`）；
* `tmux new -s train`：在后台会话中启动训练，即使本地电脑休眠断网，云端训练也不会中断；重连后执行 `tmux attach -t train` 回到现场。

---

## 五、开工前自测清单

- [ ] 能在 `proj2-minigpt/` 目录使用仓库根目录的 `.venv`，运行 `python -m src.config` 且成功打印 `17.65M` 参数量。
- [ ] 能向同伴口述说明：为何点积要除以 $\sqrt{d_k}$，以及 `head_dim = 64` 时缩放系数是多少。
- [ ] 能说出 `x` 和 `y` 在自回归语言模型中的错位关系（`y` 是 `x` 向右平移 1 位）。
- [ ] 理解为什么 `transpose` 之后需要调用 `.contiguous()` 再执行 `.view()`。

全部打勾后，请按 [DEVELOPMENT.md](DEVELOPMENT.md) 的 9 天节奏逐文件推进。

## 六、开始第 8 步前，先分清这三件事

1. **预训练学什么？** 拿一段故事，把每个位置的下一个 token 当成标签。先完成 `generate.py`，试一次贪心续写。
2. **监督微调学什么？** 给定问题和故事，示范一个短答案并教模型结束。`-100` 只写在标签里，问答的提示词仍在输入中。另加的原故事行继续按原任务训练。
3. **全参数指什么？** 所有可训练权重都参与优化。检查 `requires_grad` 与优化器参数组，权重共享只数一次。

**手算自测**　把提示词 `[10,11,12]`、答案 `[20,21]` 和结束符 `99` 连起来。先写下 `x` 和 `y`，再遮住不用评分的标签。你保留了 20 吗？到 [第 9 步](docs/09_sft_dataset.md) 核对。
