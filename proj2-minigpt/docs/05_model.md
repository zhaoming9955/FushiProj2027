# 05 · `model.py` 精读：RMSNorm、Pre-LN 组装、权重共享与 AdamW 分组

对应代码：[src/model.py](../src/model.py)

## 一、文件功能概述
写完 `attention.py` 后，我们有了单个因果多头自注意力模块，但它还只是“半层网络”——缺少归一化稳定数值、缺少 MLP 做单位置非线性变换、缺少 6 层堆叠与词表输入输出头，也还没有把参数正确分组交给优化器。

`model.py` 将这些部件组装成完整的 **`MiniGPT`** 解码器，并在同一套骨架中清晰隔离两种架构对照模式：
* **`arch_mode="gpt2"`（经典基线）**：绝对位置编码 `wpe` + `nn.LayerNorm`；
* **`arch_mode="modern"`（现代魔改）**：移除 `wpe` 改用 **RoPE** + 手写 **`RMSNorm`**。

用一个极简批次 `idx`（形状 `(2, 16)` 的整数 ID）走一遍整网前向：

```text
idx: (2, 16) int64
  ├── wte(idx) (+ gpt2 模式下的 wpe(pos)) + Dropout  ->  (2, 16, 256)
  ├── 穿过 6 个 Pre-LN TransformerBlock（Attention 残差 + MLP 残差） -> (2, 16, 256)
  ├── final_norm                                     ->  (2, 16, 256)
  ├── lm_head（与 wte 权重共享）                       ->  logits: (2, 16, 50257)
  └── 若传入 targets (2, 16)，展平算交叉熵             ->  标量 loss（初始 ≈ ln(50257) = 10.82）
```

上下游分工：
1. `attention.py`：提供核心 `CausalSelfAttention` 与 `precompute_rope_cache`；
2. `model.py`：组装完整 `MiniGPT`，并提供 `count_parameters()` 与 `configure_optimizers()`；
3. `train.py` / `generate.py`：分别调用 `model(x, y)` 训练与 `model(idx, kv_caches=...)` 生成。

---

## 二、各部件及其功能

### 1. `RMSNorm`：为什么要替代 `LayerNorm`？
标准 `LayerNorm` 对每个 token 的特征向量做两步：先减均值（平移去中心化），再除以标准差，最后乘缩放参数 $\gamma$（加偏置 $\beta$）。
**`RMSNorm`（Root Mean Square LayerNorm）** 发现在深层 Transformer 里，真正稳定梯度的是**缩放不变性**而非去中心化，因此直接去掉均值与偏置项：

$$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot w$$

* **工程实现细节**：先将输入转为 `float32` 计算平方均值与 `torch.rsqrt`（倒数平方根，比 `1 / sqrt` 更快更稳），再转回原精度乘可学习权重 `self.weight`。这样在 `fp16` / `bf16` 混合精度下不会出现平方上溢或下溢。

### 2. `MLP` 与 `TransformerBlock`（Pre-LN vs Post-LN）
* **`MLP`**：`fc_up` 把维度从 `256` 扩大 4 倍到 `1024`，经平滑激活函数 `GELU`（相比 ReLU 在负半轴有平滑小梯度，不易神经元“死亡”），再由 `fc_down` 压回 `256`。
* **Pre-LN 结构（`TransformerBlock.forward`）**：
  ```python
  attn_out, new_kv = self.attn(self.norm_1(x), ...)
  x = x + attn_out
  x = x + self.mlp(self.norm_2(x))
  ```
  * **为什么现代 GPT 全部采用 Pre-LN 而不是 2017 原论文的 Post-LN（`norm(x + sublayer(x))`）？**
    在 Post-LN 中，残差主干每过一层都要被 `LayerNorm` 拦腰截断，反向传播时梯度方差在靠近输入层迅速波动，极其依赖精细 Warmup 否则直接发散；而 Pre-LN 保留了一条从输出直达输入的**纯净加法高速公路**（`x = x + ...`），梯度可直接无损回传，因此深层模型收敛更稳。相应地，在所有 Block 结束后需要补一个 `self.final_norm`。

### 3. `MiniGPT` 的三个工业级核心细节
1. **权重共享（Weight Tying）**：`self.lm_head.weight = self.wte.weight`
   * 输入嵌入表 `wte`（`50257 × 256`）把 token ID 变成向量，输出头 `lm_head`（`50257 × 256`）把隐藏向量映射回词表打分。两者共享同一份矩阵后，模型直接省下 **12.87M** 重复参数，而且收敛更快、泛化更好。
2. **GPT-2 残差缩放初始化**：
   * 普通线性层和 Embedding 用 `N(0, 0.02)` 初始化；
   * 所有汇入残差主干的出口层（`o_proj.weight` 和 `fc_down.weight`）标准差额外除以 $\sqrt{2 L}$（本项目 `L=6`，即除以 $\sqrt{12} \approx 3.464$）。
   * **为什么？** 6 层网络有 $2L = 12$ 个残差分支不断往主干 `x` 里做加法。若每个分支方差都是 1，叠加 12 次后主干方差就会膨胀 12 倍，引发初期 Loss 暴冲；缩放后初始交叉熵稳稳落在理论值 $\ln(50257) = 10.8249$ 附近（本文件自测实测：`gpt2` 为 **`10.9482`**，`modern` 为 **`10.9113`**）！
3. **AdamW 参数分组（`configure_optimizers`）**：
   * 权重衰减（Weight Decay）相当于 L2 正则，目的是防止庞大的 2D 权重矩阵（`Linear`、`Embedding`）数值过度膨胀；
   * 但 1D 的归一化缩放系数 `norm.weight`（初始全为 1）和偏置项 `bias` 不应该被强行拉向 0，否则会扭曲归一化尺度！
   * 代码先用 `id(param)` 去重（避免权重共享的 `wte`/`lm_head` 被重复装入优化器导致重复报错），再按 `param.dim() >= 2` 与 `param.dim() < 2` 严格分为 `weight_decay=0.1` 和 `weight_decay=0.0` 两组。

### 4. `count_parameters()` 实测明细（运行 `python -m src.model`）

| 组件 | `gpt2` 基线参数量 | `modern` (RoPE+RMSNorm) 参数量 | 占比（`modern`） |
| --- | ---: | ---: | ---: |
| 共享词表 `wte` / `lm_head` | 12,865,792 | 12,865,792 | 73.15% |
| 绝对位置编码 `wpe` | 65,536 | 0 | 0.00% |
| 6 层 Attention（`q/k/v/o_proj`） | 1,572,864 | 1,572,864 | 8.94% |
| 6 层 MLP（`fc_up` + `fc_down`） | 3,145,728 | 3,145,728 | 17.89% |
| 全部 Norm（12 层内 + 1 最终） | 3,328 | 3,328 | 0.02% |
| **总可训练参数量** | **17,653,248 (17.65M)** | **17,587,712 (17.59M)** | **100.00%** |

---

## 三、设计思考与延伸
注意表中 Attention 参数量（`1.57M`，每层 $4 d^2$）恰好是 MLP 参数量（`3.15M`，每层 $8 d^2$）的 **1/2**——整个 Transformer 主体里，**三分之二的参数都在 MLP 中**！这也是为什么在 **Proj 3 的 LoRA 微调**中，只微调 Attention 的 `q_proj`/`v_proj` 虽然最省显存，但在知识密集型任务（如 408 错题解析）上把 MLP 投影层一并纳入 `target_modules` 往往能获得更高收益。
