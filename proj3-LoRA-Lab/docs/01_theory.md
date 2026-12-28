# 微调数学原理

[返回项目](../README.md) · [移位与损失](#loss) · [LoRA 手算](#lora-geometry) · [下一篇 · 训练数据](02_data.md)

预训练让模型在大量文本上练习预测下一个词元。模型有了这个基础，后训练可以用示范回答调整它完成具体任务的方式。本项目用监督微调（SFT）示范怎样写出一次 Bash 调用。SFT 决定用什么答案教模型，LoRA 决定训练时更新哪些参数。

## 1. SFT 目标函数

### 1.1 语言模型如何预测下一个词

分词器（Tokenizer）把文本切分成词元（token），再把每个词元映射到整数编号。模型输出的分数个数记作 $V$，Qwen3-1.7B 的 $V = 151{,}936$。

自回归语言模型按从左到右的顺序做“完形填空”：给它前文 token 序列 $x_{<t} = (x_1, \dots, x_{t-1})$，模型在最后一个位置输出一个长度为 $V$ 的实数打分向量 $z_{t-1} \in \mathbb{R}^{V}$，称为 logits。logits 里的每个数可以是任意正负实数，不能直接当概率，需要经过 softmax 归一化成和为 1 的概率分布：

$$P_\theta(x_t = v \mid x_{<t}) = \frac{\exp(z_{t-1, v})}{\sum_{u=1}^{V} \exp(z_{t-1, u})} \tag{1}$$

其中 $\theta$ 代表模型里的全部权重参数，$z_{t-1, v}$ 是词表第 $v$ 个词的打分。打分越高的词，经过指数函数 $\exp(\cdot)$ 放大后占到的概率越大。

训练的目标是让正确答案 $y_t$ 对应的预测概率 $P_\theta(y_t \mid x_{<t})$ 尽量接近 1。衡量预测偏差的指标叫交叉熵损失（负对数似然），对所有需要监督的位置集合 $\mathcal{M}$ 取平均：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \log P_\theta(y_t \mid x_{<t}) \tag{2}$$

为什么取 $-\ln P$ 作为惩罚？看三个具体数字就清楚：
- 模型几乎笃定正确答案（$P = 0.99$）：$-\ln(0.99) \approx 0.01$，惩罚接近 0；
- 模型拿不准（$P = 0.50$）：$-\ln(0.50) \approx 0.69$，中等惩罚；
- 模型猜错了，给正确答案极低概率（$P = 0.01$）：$-\ln(0.01) \approx 4.61$，惩罚陡增。

训练做的事情，就是不断计算损失 $\mathcal{L}_{\text{SFT}}$ 对权重 $\theta$ 的梯度，沿着让损失变小的方向微调权重。这个用带答案的“输入 → 期望回复”样本直接训练模型的过程，叫做有监督微调（Supervised Fine-Tuning，简称 SFT）。

### 1.2 Assistant-Only 损失掩码

对话模型的一条训练样本包含三段内容：系统指令（`system`）、用户提问（`user`）、模型标准回答（`assistant`）。分词后拼成一整条 token 序列，分为两段：
- 前缀 `prompt_ids`（长度为 $P$）：包含 `system`、工具定义、`user` 以及助手开头标记；
- 回复 `answer_ids`（长度为 $A$）：包含标准回答正文以及末尾的结束标记 `<|im_end|>`。

构造输入序列 $x$ 和标签序列 $y$ 时，把前缀对应的标签全部填成 `-100`，只保留回复部分的真实 token ID：

$$x = (p_1, \dots, p_P, a_1, \dots, a_A), \quad y = (\underbrace{-100, \dots, -100}_{P}, a_1, \dots, a_A) \tag{3}$$

标签为 `-100` 的位置不直接贡献交叉熵。模型仍能读到提示内容，预测回复时的梯度也可以通过注意力传回前文。式 (2) 中参与计分的位置是 $\mathcal{M} = \{t \mid y_t \neq -100\}$。

系统提示和工具定义通常比命令长得多。遮掉前缀标签，训练就能把每一个计分位置都用在助手回复和结束标记上。

### 1.3 移位交叉熵

读完位置 1，模型才开始预测位置 2。把第 1 行的分数和第 1 位的标签放在一起算，就会让模型给已经读过的词打分。

把预测过程画出来就能直观看到。假设序列有 5 个位置 `0, 1, 2, 3, 4`：
- 模型读完位置 0 的输入后，在位置 0 输出的 logits $z_0$ 是在**猜位置 1 的词**；
- 读完位置 0~1 后，位置 1 的 logits $z_1$ 是在**猜位置 2 的词**；
- 依此类推，位置 3 的 logits $z_3$ 猜的是位置 4 的词；
- 位置 4 的 logits $z_4$ 猜的是序列之外的第 5 个词，样本里没有第 5 个词的标准答案，所以丢掉不用。

因此，在 `transformers` 的 `ForCausalLM` 内部计算交叉熵时，会自动做一次一位错位：
- 预测张量裁掉最后一位：`shift_logits = logits[:, :-1, :]`
- 标签张量裁掉第一位：`shift_labels = labels[:, 1:]`

<a id="loss"></a>

#### 低维数值手算：移位交叉熵

假设一个迷你词表只有 $V = 3$ 个词（编号 `0, 1, 2`），单条样本长 5（前 2 位是提示词，后 3 位是助手回复）：

```text
位置索引 t:   0      1      2      3      4
input_ids : [ 2,     1,     0,     1,     2]   (位置 0,1 是提示；位置 2,3,4 是回复)
labels    : [-100, -100,    0,     1,     2]
```

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/14-shift-loss.svg#still">
  <img width="100%" src="../../assets/progression/14-shift-loss.svg" alt="标签左移一格，预测第一个回复词元的是 z₁。三个有效标签的损失相加再除以 3。">
</picture>

跟着标签 `0` 移动。它在原序列里排第 3 个，左移后对齐 $z_1$。第一项 `-100` 被裁掉，第二项还在，但不计分。因此分母是 3。动画把每项损失显示到小数点后四位，计算使用未舍入的概率。

模型前向计算后，在 5 个位置各输出 3 个实数打分，组成 $5 \times 3$ 矩阵 $Z$：

$$Z = \begin{bmatrix} 0 & 0 & 0 \\ 2 & 1 & 0 \\ 0 & 2 & 1 \\ 0 & 0 & 3 \\ 1 & 1 & 1 \end{bmatrix}$$

执行错位：取 `Z[:-1]`（第 0~3 行）去对齐 `labels[1:]`（第 1~4 位，即 `[-100, 0, 1, 2]`）：

| 预测步 | 模型看到的输入 | 当前行 logits $z_{t-1}$ | 经式 (1) softmax 后的概率 $P$ | 对应目标标签 $y_t$ | 单步损失 $-\ln P(y_t)$ |
| --- | --- | --- | --- | ---: | --- |
| 第 0 行 → 猜第 1 位 | `[2]` | `[0, 0, 0]` | `[0.3333, 0.3333, 0.3333]` | `-100` | 忽略 |
| 第 1 行 → 猜第 2 位 | `[2, 1]` | `[2, 1, 0]` | `[0.6652, 0.2447, 0.0900]` | `0` | $-\ln P \approx 0.4076$ |
| 第 2 行 → 猜第 3 位 | `[2, 1, 0]` | `[0, 2, 1]` | `[0.0900, 0.6652, 0.2447]` | `1` | $-\ln P \approx 0.4076$ |
| 第 3 行 → 猜第 4 位 | `[2, 1, 0, 1]` | `[0, 0, 3]` | `[0.0453, 0.0453, 0.9094]` | `2` | $-\ln P \approx 0.0949$ |

说明第 1 行概率怎么算出来的：$\exp(2) \approx 7.389$，$\exp(1) \approx 2.718$，$\exp(0) = 1$，三者之和约 $11.107$，于是第 0 个词的概率为 $7.389 / 11.107 \approx 0.6652$。第 4 行 logits `[1, 1, 1]` 被 `Z[:-1]` 裁掉。

这 4 个移位位置里，只有 3 个标签不是 `-100`（有效 token 数 $N = 3$），整条样本的平均交叉熵为：

$$\mathcal{L} \approx \frac{0.4076 + 0.4076 + 0.0949}{3} \approx 0.3034$$

#### 验证集加权平均

计算整个验证集的平均损失时，样本被分成了 $K$ 个 batch。设第 $k$ 个 batch 返回的平均损失为 $\mathcal{L}_k$、移位后实际有效的监督 token 数为 $N_k = \sum_{b,\,t \ge 1}\mathbb{I}(y^{(k)}_{b,t} \neq -100)$，全验证集精确平均损失应按 $N_k$ 加权：

$$\bar{\mathcal{L}}_{\text{val}} = \frac{\sum_{k=1}^{K} \mathcal{L}_k \cdot N_k}{\sum_{k=1}^{K} N_k} \tag{4}$$

为什么不能直接把每个 batch 的 `loss` 相加再除以批数 $K$？举个简单例子：第 1 批有 $N_1 = 3$ 个有效 token、平均损失 $\mathcal{L}_1 = 1.2$（总损失 $3.6$）；末尾第 2 批只剩 $N_2 = 1$ 个有效 token、损失 $\mathcal{L}_2 = 0.4$（总损失 $0.4$）。
- 错误的批算术平均：$(1.2 + 0.4) / 2 = 0.8$，相当于把最后 1 个 token 的发言权放大成了 3 个 token 一样大；
- 正确的 token 加权平均（式 (4)）：$(1.2 \times 3 + 0.4 \times 1) / (3 + 1) = 4.0 / 4 = 1.0$，才是全部 4 个有效 token 的真实平均损失。

### 1.4 ChatML 模板

对话模型靠特殊标记区分“谁在说话”。Qwen3 使用 ChatML 格式，当关闭思考模式（`enable_thinking=False`）并传入 `tools` 时，调用 `apply_chat_template(..., add_generation_prompt=True)` 会把 `system`、工具定义、`user` 拼接成一段格式化文本，并在末尾自动补上助手说话的开头：

```text
<|im_start|>assistant
<think>

</think>

```

训练编码必须调用完全相同的模板参数，再把标准回复正文加上单个结束符 `<|im_end|>`（token ID `151645`）接在后面。结束符同样参与交叉熵计算，用来教模型“写完 `</tool_call>` 之后下一个 token 应该输出 `<|im_end|>` 停下来”。漏掉结束符会少掉这个停止信号的监督。

---

## 2. LoRA 低秩分解

### 2.1 为什么要做低秩分解

Transformer 模型的核心运算是一连串线性变换（矩阵乘法），每个线性层内部存着一个二维权重矩阵 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$。以 Qwen3-1.7B 为例，全模型共有约 17.2 亿个参数，单份 BF16 权重占约 3.4 GB 显存。

如果做全参数微调（更新全部 17.2 亿个参数），显存里必须同时存放：
- 模型权重（BF16 约 3.4 GB，训练常用主副本 FP32 约 6.9 GB）；
- 每个参数的梯度（约 3.4~6.9 GB）；
- AdamW 优化器为每个参数维护的一阶动量和二阶动量（两份 FP32，约 13.8 GB）；
- 前向传播的中间激活值。

总显存很快突破 24~30 GB，普通 8 GB 显卡根本装不下。

LoRA（Low-Rank Adaptation）的做法很直观：**原权重矩阵 $W_0$ 全部冻结不动**（不求梯度，也不给它存优化器动量），只在旁边并联两个很“瘦”的小矩阵 $A \in \mathbb{R}^{r \times d_{\text{in}}}$ 和 $B \in \mathbb{R}^{d_{\text{out}} \times r}$，用乘积 $B A$ 来近似微调需要改动的增量 $\Delta W$。这里的中间维度 $r$ 叫做“秩”（rank），远小于 $d_{\text{in}}$ 和 $d_{\text{out}}$。

直观感受压缩幅度：把一个 $2048 \times 2048$ 的大矩阵（$4,194,304$ 个数）换成 $2048 \times 16$ 和 $16 \times 2048$ 两个细长矩阵，参数总数只有 $2 \times 2048 \times 16 = 65,536$ 个，缩小了 **64 倍**。打个比方，原本需要独立调整一张大画布上的每一个像素，现在改为只学 16 张基础笔刷（$A$）和它们的组合权重（$B$），把大矩阵的改动限制在一个低维子空间里。

按线性代数教材常用的列向量写法（输入 $x \in \mathbb{R}^{d_{\text{in}} \times 1}$），加上 LoRA 旁路后的单层输出为：

$$h = W_0 x + \frac{\alpha}{r} B A \cdot \text{Dropout}(x) \tag{5}$$

而在 PyTorch 中，为了同时处理一批 $b$ 条、每条长 $L$ 的序列，每个 token 的特征向量是**横着放成一行**的，输入张量记为 $X \in \mathbb{R}^{b \times L \times d_{\text{in}}}$。因为矩阵转置满足 $(W x)^\top = x^\top W^\top$，代码里的乘法顺序自然带上转置：

$$H = X W_0^\top + \frac{\alpha}{r} \bigl(\text{Dropout}(X) A^\top\bigr) B^\top \tag{6}$$

训练时按 `X @ A.T`、`@ B.T` 的顺序计算，特征维度从 $d_{\text{in}}$ 压到 $r$，再投到 $d_{\text{out}}$。每个词元的旁路计算量是 $O(r(d_{\text{in}} + d_{\text{out}}))$，不必为每个前向过程构造完整的 $B A$。

### 2.2 初始化推导

训练第 0 步开始时，不能把 $A$ 和 $B$ 都随机初始化，也不能把它们都设成 0：
- 如果两者都随机初始化：第 0 步 $\Delta W^{(0)} = \frac{\alpha}{r} B^{(0)} A^{(0)}$ 是一堆随机噪声，会立刻把原模型已经学好的语言能力打乱；
- 如果两者都设成 0：反向传播的梯度会永远卡死在 0，根本训不动。

标准做法是**不对称初始化**：对 $A$ 做 Kaiming 均匀随机初始化（$a = \sqrt{5}$），对 $B$ 做全零初始化。这样第 0 步满足：

$$B^{(0)} = 0 \implies \Delta W^{(0)} = \frac{\alpha}{r} B^{(0)} A^{(0)} = 0 \tag{7}$$

前向输出严格等于原始预训练模型。再看反向传播：按行向量约定，设损失函数传回本层输出端的梯度为 $G_H = \frac{\partial \mathcal{L}}{\partial H} \in \mathbb{R}^{b \times d_{\text{out}}}$，记旁路压缩后的中间结果为 $U = X A^\top \in \mathbb{R}^{b \times r}$（忽略 Dropout），根据矩阵求导链式法则：

$$\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} G_H^\top U \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} (G_H B)^\top X \in \mathbb{R}^{r \times d_{\text{in}}} \tag{8}$$

初始化时 $B=0$，所以 $A$ 的梯度为零。只要 $G_H^\top U$ 非零，第一步就能更新 $B$。此后 $A$ 也有机会收到非零梯度。下面用一组能算出具体结果的数字演示这个过程。

<a id="lora-geometry"></a>

### 2.3 低维矩阵全流程手算

把抽象维度缩小到 $d_{\text{in}} = 3$、$d_{\text{out}} = 2$、秩 $r = 1$、缩放分子 $\alpha = 2$（缩放系数 $\frac{\alpha}{r} = 2$），批大小 $b = 1$（暂不加 Dropout），设具体数值：

$$W_0 = \begin{bmatrix} 1.0 & 0.0 & -1.0 \\ 0.5 & 1.0 & 0.0 \end{bmatrix}_{2 \times 3}, \quad A^{(0)} = \begin{bmatrix} 1.0 & -1.0 & 0.5 \end{bmatrix}_{1 \times 3}, \quad B^{(0)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}_{2 \times 1}$$

$$X = \begin{bmatrix} 1.0 & 2.0 & -1.0 \end{bmatrix}_{1 \times 3}$$

**步骤 1：第 0 步前向（式 (6)、式 (7)）**

1. 冻结主干（$1 \times 3$ 乘 $3 \times 2$）：
   $$X W_0^\top = \begin{bmatrix} 1.0 & 2.0 & -1.0 \end{bmatrix} \begin{bmatrix} 1.0 & 0.5 \\ 0.0 & 1.0 \\ -1.0 & 0.0 \end{bmatrix} = \begin{bmatrix} 2.0 & 2.5 \end{bmatrix}_{1 \times 2}$$
2. 旁路把三个输入分量压到一个数（$1 \times 3$ 乘 $3 \times 1$）：
   $$U^{(0)} = X (A^{(0)})^\top = \begin{bmatrix} 1.0 \cdot 1.0 + 2.0 \cdot (-1.0) + (-1.0) \cdot 0.5 \end{bmatrix} = \begin{bmatrix} -1.5 \end{bmatrix}_{1 \times 1}$$
3. 旁路再投影回 $d_{\text{out}} = 2$（$1 \times 1$ 乘 $1 \times 2$）并乘缩放因子 2：
   $$\Delta H^{(0)} = 2 \cdot \begin{bmatrix} -1.5 \end{bmatrix} \begin{bmatrix} 0 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 0 \end{bmatrix}_{1 \times 2}$$
4. 主干加旁路：$H^{(0)} = \begin{bmatrix} 2.0 & 2.5 \end{bmatrix}$，与未加 LoRA 时完全一致。

**步骤 2：第 1 步反向传播（式 (8)）**

假设损失函数传回本层输出端的梯度是 $G_H = \begin{bmatrix} 1.0 & -2.0 \end{bmatrix}_{1 \times 2}$：

$$\frac{\partial \mathcal{L}}{\partial B} = 2 \cdot \begin{bmatrix} 1.0 \\ -2.0 \end{bmatrix} \begin{bmatrix} -1.5 \end{bmatrix} = \begin{bmatrix} -3.0 \\ 6.0 \end{bmatrix}_{2 \times 1}, \qquad \frac{\partial \mathcal{L}}{\partial A} = 2 \cdot \left(\begin{bmatrix} 1.0 & -2.0 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \end{bmatrix}\right)^\top X = \begin{bmatrix} 0 & 0 & 0 \end{bmatrix}_{1 \times 3}$$

取步长 $\eta = 0.1$ 做一次梯度下降（新参数 = 旧参数 $-$ 步长 $\times$ 梯度）：冻结的 $W_0$ 保持不变，$A$ 梯度为 0 保持不变，$B$ 更新为非零：

$$B^{(1)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} -3.0 \\ 6.0 \end{bmatrix} = \begin{bmatrix} 0.3 \\ -0.6 \end{bmatrix}_{2 \times 1}, \qquad A^{(1)} = \begin{bmatrix} 1.0 & -1.0 & 0.5 \end{bmatrix}_{1 \times 3}$$

**步骤 3：更新一次后的前向与反向**

图中同一列的两个数相乘，三列的乘积相加，得到 $-1.5$。更新后的 $B$ 已经有了两个非零分量，乘上缩放系数 2，就能算出横向和纵向的改变量。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/15-lora-product.svg#still">
  <img width="100%" src="../../assets/progression/15-lora-product.svg" alt="1×1、2×(−1)、(−1)×0.5 相加得到 −1.5。乘以 2 和 [0.3, −0.6] 得到 [−0.9, 1.8]。">
</picture>

输入同样的 $X$、上游梯度 $G_H = \begin{bmatrix} 1.0 & -2.0 \end{bmatrix}$：

1. 旁路增量不再为 0：$\Delta H^{(1)} = 2 \cdot \begin{bmatrix} -1.5 \end{bmatrix} \begin{bmatrix} 0.3 & -0.6 \end{bmatrix} = \begin{bmatrix} -0.9 & 1.8 \end{bmatrix}$，输出变为：
   $$H^{(1)} = \begin{bmatrix} 2.0 & 2.5 \end{bmatrix} + \begin{bmatrix} -0.9 & 1.8 \end{bmatrix} = \begin{bmatrix} 1.1 & 4.3 \end{bmatrix}$$
2. 反向传播计算 $G_H B^{(1)} = 1.0 \cdot 0.3 + (-2.0) \cdot (-0.6) = 1.5$，此时 $A$ 首次收到非零梯度：
   $$\frac{\partial \mathcal{L}}{\partial A} = 2 \cdot 1.5 \cdot \begin{bmatrix} 1.0 & 2.0 & -1.0 \end{bmatrix} = \begin{bmatrix} 3.0 & 6.0 & -3.0 \end{bmatrix}_{1 \times 3}$$

**秩为 1 时，增量只能沿一条直线变化。** 沿用这组 $A$ 和更新后的 $B$，把第三个输入固定为 0，让前两个输入 $u,v$ 自由变化。此时 $XA^\top=u-v$，每个点的增量都是 $(u-v)[0.6,-1.2]$。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/16-rank-one.svg#still">
  <img width="100%" src="../../assets/progression/16-rank-one.svg" alt="转动网格，沿 u−v 方向投影，再沿 [0.6, −1.2] 方向展开。两维输入得到的增量都在同一条直线上。">
</picture>

追踪 $(2,0)$ 和 $(1,-1)$。它们原本相隔一段距离，但 $u-v$ 都等于 2，最后重合在 $(1.2,-2.4)$。图中压成直线的是 **LoRA 旁路的增量**，完整输出还要加上冻结层的结果。实际训练用 $r=16$，每个投影的权重增量秩最多为 16。

**步骤 4：权重合并验证（式 (9)）**

以第 1 次更新后的权重为例，离线计算 $\Delta W = \frac{\alpha}{r} B^{(1)} A^{(1)}$（$2 \times 1$ 乘 $1 \times 3$）：

$$\Delta W = 2 \begin{bmatrix} 0.3 \\ -0.6 \end{bmatrix} \begin{bmatrix} 1.0 & -1.0 & 0.5 \end{bmatrix} = \begin{bmatrix} 0.6 & -0.6 & 0.3 \\ -1.2 & 1.2 & -0.6 \end{bmatrix}_{2 \times 3}$$

直接加回冻结权重 $W_0$：

$$W_{\text{merged}} = W_0 + \Delta W = \begin{bmatrix} 1.6 & -0.6 & -0.7 \\ -0.7 & 2.2 & -0.6 \end{bmatrix}_{2 \times 3}$$

用合并后的单个矩阵做线性变换：

$$X W_{\text{merged}}^\top = \begin{bmatrix} 1.0 & 2.0 & -1.0 \end{bmatrix} \begin{bmatrix} 1.6 & -0.7 \\ -0.6 & 2.2 \\ -0.7 & -0.6 \end{bmatrix} = \begin{bmatrix} 1.6 - 1.2 + 0.7 & -0.7 + 4.4 + 0.6 \end{bmatrix} = \begin{bmatrix} 1.1 & 4.3 \end{bmatrix}$$

和步骤 3 里走旁路算出的 $H^{(1)} = \begin{bmatrix} 1.1 & 4.3 \end{bmatrix}$ 逐元素完全相等。

### 2.4 缩放因子

前向里的常数 $\frac{\alpha}{r}$ 用来解耦“秩 $r$”和“步幅量级”。如果不除以 $r$，把 $r$ 从 8 翻倍到 16 时，$B A$ 的求和项数翻倍，输出幅度和梯度量级也会跟着变大，原本调好的学习率可能失效。除以 $r$ 并配一个超参 $\alpha$ 后，只要保持 $\frac{\alpha}{r}$ 接近（本实验取 $r=16, \alpha=32$，比值 $2.0$），换不同的 $r$ 做实验时学习率基本不用重调。

### 2.5 目标线性层参数量

Qwen3-1.7B 堆叠了 28 个相同的 Transformer Block，每个 token 的隐层向量维度 $d = 2048$，前馈网络中间维度 $d_{\text{ff}} = 6144$。每一层里有 7 个主要的线性投影矩阵：

- 注意力子层（Grouped-Query Attention，多个查询头共享键值头，因此 $K, V$ 输出维度只有 $Q$ 的一半）：
  $$Q = X W_q^\top,\quad K = X W_k^\top,\quad V = X W_v^\top,\quad O = \text{Attn}(Q,K,V) W_o^\top$$
  权重形状：$W_q, W_o \in \mathbb{R}^{2048 \times 2048}$，$W_k, W_v \in \mathbb{R}^{1024 \times 2048}$。
- SwiGLU 前馈子层（两条线性支路做门控相乘后压回 2048 维）：
  $$\text{FFN}(X) = \bigl(\text{SiLU}(X W_{\text{gate}}^\top) \odot (X W_{\text{up}}^\top)\bigr) W_{\text{down}}^\top$$
  权重形状：$W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{6144 \times 2048}$，$W_{\text{down}} \in \mathbb{R}^{2048 \times 6144}$。

28 个块各有 7 个线性层，共给 $28 \times 7 = 196$ 层加上旁路。单个形状 $(d_{\text{out}}, d_{\text{in}})$ 的层新增 $r(d_{\text{in}} + d_{\text{out}})$ 个参数，全模型总可训练参数量为：

$$\sum_{\ell=1}^{28} \sum_{m \in \mathcal{T}} r(d_{\text{in}}^{(m)} + d_{\text{out}}^{(m)}) = 28 \times 16 \times \bigl[2(2048+2048) + 2(2048+1024) + 3(2048+6144)\bigr] = 17,432,576$$

只占全模型 $1,738,007,552$ 个参数的 $1.00\%$。

### 2.6 混合精度

深度学习里常用两种浮点数格式：
- **FP32（单精度，4 字节）**：1 位符号 + 8 位指数 + 23 位尾数，能精确表示约 7 位有效十进制数字。
- **BF16（脑浮点，2 字节）**：1 位符号 + 8 位指数 + 7 位尾数，表示范围和 FP32 一样大（不易溢出），但精度粗糙，只剩约 2~3 位有效数字。

在 BF16 里，`1.0` 上方能表示的下一个最小数字是 $1 + 2^{-7} = 1.0078125$。如果直接用 BF16 存可训练权重，做一次微小更新 `1.0 + 0.001`，结果会被四舍五入回 `1.0`，这一次梯度更新就白算了。

因此训练时采用混合精度：
- 冻结不更新的基座权重 $W_0$ 存成 **BF16**，省下一半显存（约 3.4 GB）；
- 可训练的 $A, B$ 只有 1,743 万参数，存成 **FP32** 也仅占约 70 MB，既省显存又能精确累积每一步小更新。前向时只把旁路输入临时转成 FP32 算完增量，再转回 BF16 加到主干输出上。

### 2.7 权重合并

训练结束切到推理模式（关闭 Dropout）后，由矩阵乘法分配律：

$$X W_0^\top + \frac{\alpha}{r} (X A^\top) B^\top = X \left(W_0 + \frac{\alpha}{r} B A\right)^\top = X W_{\text{merged}}^\top \tag{9}$$

把 $\Delta W = \frac{\alpha}{r} B A$ 直接加回 $W_0$ 并去掉旁路包装。合并后的模型文件和原始 `Qwen3-1.7B` 结构完全相同，部署推理时不增加任何额外乘法。

---

## 3. 训练优化机制

### 3.1 梯度累积

批大小（Batch Size）太小时（例如一次只算 2 条样本），单批梯度受个别样本波动影响很大，训练容易震荡；但如果直接把批大小调到 16，8 GB 显卡又会显存溢出（OOM）。

梯度累积用时间换空间：每次只喂 $B_{\text{micro}} = 2$ 条样本做前向和反向，但**不立刻更新权重**，而是把梯度留在显存的 `.grad` 里叠加。连续累加 $M = 8$ 个微批后，再统一调用一次 `optimizer.step()`，一次完整更新共用 $2 \times 8 = 16$ 条样本。这里对各微批的平均损失等权求平均。若各微批的有效词元数不同，结果会与把 16 条样本合成一批、按词元求平均有所不同：

$$\sum_{i=1}^{M} \nabla_\theta \left(\frac{\mathcal{L}_i}{M}\right) = \nabla_\theta \left(\frac{1}{M} \sum_{i=1}^{M} \mathcal{L}_i\right) \tag{10}$$

唯一要注意的是每个 epoch 末尾的余数批。假设总共有 3 个微批，各自真实梯度为 $g_1 = 2, g_2 = 4, g_3 = 6$，目标累积步数 $G = 2$：
- 第 1 窗口（微批 1、2）：窗口内有 2 个微批，$M = 2$，累计梯度 $2/2 + 4/2 = 3$（前两批均值）。
- 第 2 窗口（末尾只剩微批 3）：窗口内实际只有 1 个微批，必须取 $M = \min(G, \text{remaining}) = 1$，累计梯度 $6/1 = 6$。如果死板地除以 $G = 2$，末尾微批的梯度会被错压成一半（3）。

### 3.2 梯度检查点

正常前向传播时，为了给反向传播求导用，PyTorch 会把 28 层里每一层的中间计算结果（激活张量）全部留在显存里，这是训练显存的主要消耗项。

开启梯度检查点（Gradient Checkpointing）后，前向只保留每层的入口张量，中间过程全部随算随丢；反向传播退回到某层时，临时把这一层重新前向算一遍来拿中间值。这样多花约 20%~30% 训练时间，却把 8 GB 显卡上的峰值显存压到 5 GB 左右。

基座冻结时会触发一个常见报错：词嵌入层 `embed_tokens` 被冻结了，它输出的向量默认带 `requires_grad = False`。PyTorch 的检查点机制看到某层输入张量都不需要梯度，就会直接跳过构造该层的反向图，导致后面挂在层内的 LoRA 参数收不到任何梯度。在开启检查点之前调用 `model.enable_input_require_grads()`，给词嵌入输出挂一个钩子把 `requires_grad` 强制设为 `True`，反向链条就能贯通全部 28 层。同时必须设置 `model.config.use_cache = False`，关闭仅用于推理的 KV Cache。

### 3.3 梯度裁剪

训练中偶尔会遇到特别难的样本，算出极大的梯度把权重一步拉飞。梯度裁剪在优化器更新之前，把所有可训练参数的梯度拼在一起算总长度（全局 L2 范数 $\|g\|_2 = \sqrt{\sum_p \|\nabla_p \mathcal{L}\|_2^2}$），只要超过阈值 $c = 1.0$，就整体按比例缩回 $c$：

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\|g\|_2}\right) \tag{11}$$

例如全模型梯度向量是 $g = [3, 4]$，长度为 $\sqrt{3^2 + 4^2} = 5 > 1.0$，乘上 $1/5$ 后变成 $[0.6, 0.8]$：前进方向完全没偏，步子被稳稳限制在安全范围内。

### 3.4 余弦学习率调度

学习率决定了每一步沿梯度走多远。全程固定一个学习率往往两头不讨好：刚开始时 $B$ 刚离开零点、AdamW 的二阶动量估计还不稳，大步子容易震荡；后期接近最优解时，大步子又会在谷底来回跨过最低点。

本脚本采用线性预热（Warmup）接余弦退火（Cosine Decay）。设总更新步数为 $S_{\text{total}}$，前 5% 为预热步数 $S_w = \max(1, \lfloor 0.05 \cdot S_{\text{total}} \rfloor)$，峰值学习率 $\eta_{\max} = 10^{-4}$：

$$\eta(s) = \begin{cases} \eta_{\max} \cdot \dfrac{s}{S_w}, & s < S_w \\[8pt] \dfrac{1}{2}\eta_{\max}\left(1 + \cos\!\left(\pi \dfrac{s - S_w}{S_{\text{total}} - S_w}\right)\right), & s \ge S_w \end{cases} \tag{12}$$

- 第 $0 \to S_w$ 步：学习率从 0 匀速抬升到 $10^{-4}$，平稳起步；
- 第 $S_w \to S_{\text{total}}$ 步：按余弦曲线从 $10^{-4}$ 缓缓降到 0，后期精细收敛。

优化器使用 AdamW（`weight_decay = 0.01`），每次更新额外把参数朝 0 方向轻轻拉回一点，避免低秩矩阵数值无限膨胀导致过拟合。

### 3.5 最优权重快照

训练步数不是越多越好，后期可能出现训练集损失继续降、验证集损失反而抬头（过拟合）。脚本每隔 50 步按式 (4) 测一次验证集加权损失，只有创下新低时才把当前 392 个低秩张量备份到 CPU。训练结束时，无论最后一步是不是最低点，都用验证集损失最低的那份快照合并导出。

---

## 4. SFT 的能力边界

SFT 本质上是在给定输入下提高参考答案序列的条件概率，最擅长解决两类问题：

1. **格式遵守**：稳定输出单个 `<tool_call>` 包装的合法 JSON，写完立即输出 `<|im_end|>` 停止。
2. **常见命令映射**：把常见中文需求稳定翻译成 `head`、`tail`、`grep`、`wc`、`find`、`sort`、`awk`、`git` 的正确组合。

SFT 的局限在于它只见过“正确答案”（正例），没有直接惩罚“语法完全合法、但细节差一点”的近邻错误（例如 CSV 把第 4 列看成第 3 列，或稳定排序时多加了一个破坏原序的第二键）。要进一步减少这类错误，通常需要分析错题补做定向数据，或在 SFT 之后引入利用沙箱对错信号训练的偏好优化方法（DPO 或强化学习）。
