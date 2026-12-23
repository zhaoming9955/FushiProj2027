# 04 · `attention.py` 精读：手撕因果多头自注意力、RoPE 与 KV Cache

对应代码：[src/attention.py](../src/attention.py) ｜ 单元测试：[tests/test_attention.py](../tests/test_attention.py)

> **课堂核心要求**：本文件是整个 Proj 2 乃至大模型底层原理的心脏，**严禁整段让 AI 生成**。请配合下文的数值样例和形状表逐行手敲，并用单元测试亲眼验证未来信息零泄漏。

## 一、文件功能概述
写完 `dataset.py` 后，我们拿到了 `(B, T)` 的错位输入批次，但此时每个位置的词向量还是彼此孤立的“信息孤岛”——位置 `t` 既不知道前面有哪些关键词，也不知道自己距离那些关键词有多远。

`attention.py` 一次解决三大核心问题：
1. **跨位置检索（`CausalSelfAttention`）**：让位置 `t` 并行向 `0..t` 所有历史位置发 Query 检索线索并加权聚合 Value，同时用下三角掩码严防偷看未来 `t+1..T-1`；
2. **相对位置感知（`RoPE`）**：在 `modern` 架构中通过二维旋转矩阵把位置信息直接注入 $Q$ 和 $K$，使点积只依赖相对距离 $m - n$；
3. **推理加速接口（`kv_cache`）**：在自回归逐词生成阶段缓存历史 $K$ 和 $V$，避免每多生成一个字就把前面几百个字全部重算一遍。

用一条极简的 4-token 句子（设 `B=1, T=4, C=8, nh=2, hs=4`）追踪数据流向：

```text
输入 x: ["Once", "upon", "a", "time"]  ->  形状 (1, 4, 8)
  ├── q_proj / k_proj / v_proj + 拆 2 头  ->  q, k, v 各为 (1, 2, 4, 4)
  ├── (modern 模式) RoPE 对 q, k 按位置 0,1,2,3 旋转（v 不旋转）
  ├── scores = q @ k^T / sqrt(4)          ->  (1, 2, 4, 4)
  ├── 下三角掩码遮挡右上角（j > i 填 -inf） ->  第 2 位 "a" 只能给 [0,1,2] 分配非零权重
  ├── attn_weights @ v                    ->  (1, 2, 4, 4)
  └── transpose(1,2).contiguous().view + o_proj -> (1, 4, 8)
```

上下游分工：
1. `attention.py`：专注实现单个多头因果自注意力层与 RoPE 工具函数；
2. `model.py`：把 `CausalSelfAttention` 与 `MLP`、`Norm` 拼成 `TransformerBlock`，堆叠成 6 层 `MiniGPT`；
3. `tests/test_attention.py`：用前向扰动法和反向梯度法双重证明因果掩码零泄漏。

---

## 二、各部件及其功能

### 1. `precompute_rope_cache()` 与 `apply_rotary_emb()`：RoPE 旋转位置编码
传统的 GPT-2 是在输入层直接加一张可学习的绝对位置表 `wpe`；现代 LLM（LLaMA、Qwen2.5、DeepSeek）几乎全部换成了 **RoPE（Rotary Position Embedding）**。

* **数学直觉**：把单个头维度 `hs = 64` 拆成 `32` 对二维坐标 $(x_1, x_2)$，第 $i$ 对分配角频率 $\theta_i = 10000^{-2i / d_k}$。处于位置 $m$ 的向量，每一对坐标逆时针旋转角度 $m\theta_i$：

$$\begin{bmatrix} x_1' \\ x_2' \end{bmatrix} = \begin{bmatrix} x_1 \cos(m\theta_i) - x_2 \sin(m\theta_i) \\ x_1 \sin(m\theta_i) + x_2 \cos(m\theta_i) \end{bmatrix}$$

* **为什么这么神奇？** 当位置 $m$ 的旋转查询 $R_m q$ 与位置 $n$ 的旋转键 $R_n k$ 做点积时，根据三角函数和差角公式，绝对位置 $m$ 和 $n$ 会自然抵消，点积结果**只依赖相对距离 $m - n$**！
* **代码细节**：
  * 采用与 LLaMA / Qwen2.5 一致的**半切分配对**（`x1 = x[..., :half]`, `x2 = x[..., half:]`）；
  * 在 `float32` 下完成三角乘法再 `.to(x.dtype)`，防止 FP16 下角度累加产生精度漂移；
  * **只旋转 $Q$ 和 $K$，不旋转 $V$**：因为位置关系只需要决定“关注谁（注意力权重）”，内容提取由 $V$ 承担。

### 2. `CausalSelfAttention.__init__`：显式四投影 + `register_buffer`
* **为什么不用融合的 `Linear(C, 3*C)` 而显式写 `q_proj`、`k_proj`、`v_proj`、`o_proj`？**
  1. 数学上完全等价，但初学者不用费力阅读 `.split(C, dim=2)` 的切片技巧；
  2. [Proj 3 的 LoRA 配置](../../proj3-LoRA-Lab/chapters/05-sft.md)沿用这四个名字。`--target attn` 只给四个注意力投影挂适配器，默认的 `--target all` 还包括 Qwen3 的三个前馈投影。
* **为什么用 `register_buffer("causal_mask", ...)` 而不是普通属性 `self.causal_mask = ...`？**
  * 如果写成普通 Python 属性，执行 `model.to("cuda")` 时该掩码仍留在 CPU 上，前向计算立刻报设备不匹配错误；
  * 如果写成 `nn.Parameter`，优化器又会错误地给它算梯度并改写掩码；
  * `register_buffer` 恰好居中：**随模型自动迁移设备和保存，但绝不参与梯度更新**。

### 3. `CausalSelfAttention.forward`：七步张量演变表
设训练阶段 `B=32, T=256, C=256, nh=4, hs=64`（增量解码阶段 `T=1, T_kv=start_pos+1`）：

| 步骤 | 代码核心操作 | 输出张量形状 | 漏写 / 写错会怎样？ |
| --- | --- | --- | --- |
| 1 | `q/k/v_proj(x).view(B, T, nh, hs).transpose(1, 2)` | `(B, nh, T, hs)` | 若不 `transpose(1, 2)`，直接 `view(B, nh, T, hs)` 会把相邻 token 的通道错乱揉在一起！ |
| 2 | `apply_rotary_emb(q/k, cos, sin, start_pos)` | `(B, nh, T, hs)` | 增量解码若漏传 `start_pos`，新生成的每个词都会被误认为位于位置 `0`，生成立刻乱码。 |
| 3 | `torch.cat((past_k, k), dim=2)` | `(B, nh, T_kv, hs)` | `kv_cache` 拼接维度写错会破坏序列长度轴。 |
| 4 | `torch.matmul(q, k.transpose(-2, -1)) * self.scale` | `(B, nh, T, T_kv)` | 漏乘 `1 / sqrt(hs)` 会导致点积方差放大 64 倍，Softmax 饱和梯度消失。 |
| 5 | `scores.float().masked_fill(~mask_slice, float("-inf"))` + `softmax` | `(B, nh, T, T_kv)` | **重点**：若在 `float16` 上直接填 `-inf` 易触发数值溢出出 `NaN`；先升 `float32` 再填 `-inf` 做 Softmax，既让被遮挡的未来位置权重**严格为 `0.0`**，又彻底免疫 FP16 溢出。 |
| 6 | `torch.matmul(attn_weights, v)` -> `.transpose(1, 2).contiguous().view(B, T, C)` | `(B, T, C)` | 漏写 `.contiguous()` 会触发经典的 `RuntimeError: view size is not compatible...`。 |
| 7 | `self.resid_dropout(self.o_proj(out))` | `(B, T, C)` | `o_proj` 把 4 个独立注意力头拼接后的信息跨头混合。 |

> **关键语义核对**：
> * `causal_mask` 中 `True` 表示**允许可见**（过去与当前位置），`False` 表示**遮挡未来位置**；因此 `masked_fill(~mask_slice, float("-inf"))` 用取反符号 `~` 把未来位置设为负无穷，使 Softmax 后未来权重严格变为 `0`。
> * `self.attn_dropout` 与 `self.resid_dropout` 在 `model.train()` 下**生效**，在 `model.eval()` 下**关闭**。

### 4. 因果零泄漏与 KV Cache 双重单元测试（`tests/test_attention.py`）
为什么必须写独立的单元测试？因为注意力掩码哪怕偏了 1 列，训练 Loss 反而会“假装暴降”（因为模型学会了偷看答案），肉眼极难发现。`tests/test_attention.py` 提供了 5 项硬核断言：
1. **前向扰动法**：给第 `split_t` 位及之后的输入暴力加上 `+50.0`，断言 `0 .. split_t - 1` 的输出与原输出在 `1e-6` 精度内完全相同；
2. **反向梯度法**：只对位置 `4` 的输出求和并 `.backward()`，断言位置 `5..9` 的输入梯度绝对值最大值**严格等于 `0.0`**；
3. **RoPE 相对位置不变性**：将 `(m=2, n=5)` 整体平移 7 位到 `(m=9, n=12)`，断言 `q @ k` 点积严格相等；
4. **全模型 KV Cache 等价性**：对 `gpt2` 与 `modern` 两种模式，断言 Prefill + 逐 token 增量解码得到的全序列 logits 与一次性整段前向完全一致；
5. **RMSNorm 数值对齐**：逐公式比对输出。

---

## 三、设计思考与延伸（复试高频考点）
1. **KV Cache 省了什么计算，增加了什么显存开销？**
   * **省了什么**：每生成一个新 token 时，如果不缓存历史，模型要对长度 $t$ 的整段历史重算 $Q, K, V$ 和 $t \times t$ 注意力矩阵，生成 $N$ 个 token 总计算量为 $O(N^3)$（线性投影 $O(N^2)$ + 注意力 $O(N^3)$）；有了 KV Cache 后，每步只需对**最新 1 个 token** 算 $q_t, k_t, v_t$ 并与缓存拼接，注意力退化为 `1 × t` 向量-矩阵乘，总计算量降为 $O(N^2)$。
   * **增加了什么显存**：每个样本需常驻存储 $2 \times L \times n_h \times T \times d_k \times \text{bytes}$ 的历史 $K, V$ 张量（`2` 代表 K 和 V）。当上下文长到 32K/128K 时，KV Cache 显存会反超模型权重本身——这正是现代大模型（如 Qwen2.5）引入 **GQA（Grouped-Query Attention）** 与 **PagedAttention** 的根本动机！
2. **为什么教学代码手写 `matmul + softmax` 而不直接一行调用 `F.scaled_dot_product_attention`？**
   本课核心目标是透视每一维张量与掩码机制；掌握原理后，工业部署可一键切换 PyTorch 内置 FlashAttention 内核提速，两者数学结果等价。
